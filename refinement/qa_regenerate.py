"""개발 오답은 집계만 일반화한다. 독립 학습 질문의 전체 답안을 생성 프롬프트별로 비교한다."""
import copy
import json
import re
import sys
from collections import Counter

from curriculum import archive, packed
from decision_review import FOCUS, revision
from machine import api, teacher
from qa_panel import PROTOCOL, TARGET, ensure_sources, read_panel, stream
from review_methods import TOPIC, grounded_text, observations, review_patterns
from shared import CFG, HOME, data_digest, digest, freeze, question_text, read, steps, units_db

METHOD = "원래 질문의 각 요구와 순서, 사용할 선행 결과, 병렬로 처리할 요구를 식별한다. 각 목표에 무엇을 조회하고 어떤 근거에서 다음 판단을 할지 한국어로 작성한다."
OUTPUT = """MCP 학습 예시 작성자다. 이번 생성 방법에 따라 원래 학습 질문과 전체 기준 답안을 읽고 첫 계획부터 종료까지 답안 전체를 다시 작성한다. 첫 계획의 목표는 해당 질문에 맞는 문장으로 직접 쓴다. 미래의 반환값을 단정하지 않는다. 기존 목표에 문장 하나를 덧붙이거나 수정 명령을 제출하지 않는다.
원본의 질문을 글자 단위로 유지한다. 반환 형식은 question과 answers 두 필드의 JSON 객체다. answers는 모든 assistant 턴의 완전한 JSON 객체 목록이다. 계획 ID, 도구, 의존관계, 호출 인수 및 순서, update, 종료를 원본과 일치시킨다. 근거 확인은 해당 예시에 필요한 목표에 자연스럽게 통합한다. 실제 도구 반환은 환경이 제공한다."""
GENERALIZE = """개발용 실행 오류의 유형별 빈도와 익명화한 행동 대조를 보고 다른 서비스에도 적용할 판단 기준을 작성한다. principles 배열에 trigger, check, boundary 세 필드가 있는 객체를 한두 개 제출한다. 언제 어떤 공개 근거를 대조하고 언제 적용하지 않는지 한국어로 쓴다. 개별 사례, 수치, 이름, 도구명은 쓰지 않는다. 현재 질문·계획·이미 받은 결과만 사용할 수 있다."""
REWRITE = """학습 답안 작성 방법을 편집한다. 입력은 직전 방법, 이번 조건의 관점, 일반화된 오류 리뷰뿐이다. 가장 적합한 판단·근거 확인 단계를 한두 개 추가하거나 불필요한 단계를 제거해 독립적으로 사용할 완전한 한국어 방법을 작성한다. 각 단계는 공개된 질문·계획·조회 결과로 수행한다. 예시나 도구·필드 이름, 개별 문항에 붙일 정형 문구는 작성하지 않는다. JSON 필드 steps에 최종 단계 문장들을 순서대로 제출한다."""
JUDGE = """독립 학습 문항의 원 질문·기준 답안·재작성 답안을 대조한다. 원문 조건, 요청된 순위·식별자의 출처, 의존관계, 남은 요구와 종료를 점검한다. 생성 방법이 이 문항에 해당하면 실제 판단에 반영됐는지, 해당하지 않으면 불필요한 확인을 강제했는지 확인한다. 근거가 맞지 않으면 revise로 되돌린다. JSON 필드는 verdict(accept/revise), reason(이유), application(applied/boundary/control), turn(1부터 세는 assistant 응답 번호), quote(그 응답 중 판단을 보여 주는 원문 일부)다. 근거를 첫 계획에서 인용할 때는 goal 문구를 그대로 사용한다."""


def configured(cycle):
    path = HOME / "generalized-qa-schedule.json"
    if not path.is_file():
        return False
    spec = read(path)
    if spec["protocol"] != PROTOCOL or spec["target"] != TARGET:
        raise ValueError("Unknown authoring protocol")
    return cycle in spec["cycles"]


def whole(row):
    """원문은 요약·잘림 없이 포함한다. 도구 계약을 포함한 system 메시지도 보관한다."""
    return {"messages":row["messages"],"supervised_message_indices":row["supervised_message_indices"]}


def ask(system,material,name,validate,salt,budget=8192,output_schema=None,examples=()):
    original=[{"role":"system","content":system}]
    for pair in examples:
        original.extend([{"role":"user","content":packed(pair["input"])},
                         {"role":"assistant","content":packed(pair["output"])}])
    original.append({"role":"user","content":packed(material)})
    issues=[]
    response_format=({"type":"json_schema","json_schema":{"name":name,"strict":True,"schema":output_schema}}
                     if output_schema is not None else {"type":"json_object"})
    for attempt in range(4):
        messages=list(original)
        if issues:messages.append({"role":"user","content":"직전 검수 의견을 반영해 같은 대상의 완전한 JSON을 다시 제출하세요. "+issues[-1]})
        payload={"model":CFG["teacher_alias"],"messages":messages,"temperature":0.35 if not attempt else 0.55,
                 "seed":int(data_digest([name,salt,attempt])[:7],16),"max_tokens":min(16384,budget+attempt*1536),
                 "reasoning_effort":"low","response_format":response_format}
        from urllib.error import HTTPError
        try:reply=api("chat/completions",payload,timeout=600)
        except HTTPError as err:
            if err.code not in (400,422) or response_format["type"]!="json_schema":raise
            detail=err.read(2048).decode(errors="replace").lower()
            if not any(term in detail for term in ("schema","structured","response_format","grammar")):raise
            response_format={"type":"json_object"};payload["response_format"]=response_format
            reply=api("chat/completions",payload,timeout=600)
        try:
            from step_curriculum import parse_choice
            if output_schema is not None and reply["choices"][0]["message"].get("tool_calls"):
                raise ValueError("CoT 편집 결과는 최종 JSON 텍스트로 제출하세요")
            result=parse_choice(reply["choices"][0],name);validate(result)
            return result,{"model":reply["model"],"response_id":reply["id"],"material_sha256":data_digest(material),
                           "system_sha256":data_digest(system),"response_sha256":data_digest(result),
                           "input_tokens":reply["usage"]["prompt_tokens"],"output_tokens":reply["usage"]["completion_tokens"],
                           "finish_reason":reply["choices"][0]["finish_reason"],"repairs":issues,
                           **({"examples_sha256":data_digest(examples)} if examples else {}),
                           **({"request_sha256":data_digest(payload),"response_format":response_format["type"],
                               "output_schema_sha256":data_digest(output_schema)} if output_schema is not None else {})}
        except (ValueError,KeyError,IndexError,TypeError) as error:issues.append(str(error)[:450])
    from step_curriculum import Rejected
    raise Rejected(packed(issues))


def demand_question(q, row):
    if q != question_text(row):
        raise ValueError("원래 학습 질문을 글자 단위로 그대로 유지하세요")


def evidence_contract(row):
    """정답 호출에서 실제 관측된 식별자를 역추적한다. 사용자에게 주어진 순위만 서술 검산 대상으로 삼는다."""
    from prompt_steps import FIELD_ALIASES, RANK_NAMES
    work=steps(row);plan={t["id"]:t for t in work[0][1]["plan"]};seen={};links=[];hidden=set()
    q=next(m["content"] for m in row["messages"] if m["role"]=="user")
    for ix,turn in work:
        calls=turn["tool_calls"]
        if not calls:continue
        actual=json.loads(row["messages"][ix+1]["content"])["results"]
        for rid,call,obs in zip(turn["update"]["execute"],calls,actual,strict=True):
            target=plan[rid];goal=re.sub(r"\s+","",target["goal"])
            for field,value in call["arguments"].items():
                if field not in FIELD_ALIASES:continue
                if isinstance(value,str) and len(value)>=6 and value not in q:hidden.add(value)
                for parent in target["after"]:
                    ranks=[i for i,v in enumerate(seen.get(parent,[]),1) if isinstance(v,dict) and v.get(field)==value]
                    if len(ranks)!=1:continue
                    rank=ranks[0]
                    if any(v in goal for v in RANK_NAMES.get(rank,())) or re.search(fr"(?<!\d){rank}(?:번째|번행|순위|행)",goal):
                        links.append({"requirement":rid,"source":parent,"rank":rank,"field":field,"destination":call["name"],"multiple_lists":len(target["after"])>1})
            seen[rid]=obs.get("output",{}).get("rows",[]) if isinstance(obs.get("output"),dict) else []
    return links,hidden


def reconstruct(row,answer,question):
    """학습할 assistant 본문은 OSS가 제출한 완전한 각 턴을 사용한다. 환경 메시지는 원천 그대로 사용한다."""
    if set(answer)!={"question","answers"} or answer["question"]!=question:raise ValueError("배정된 질문 전체와 answers를 제출하세요")
    demand_question(question,row);notes=answer["answers"];source=steps(row)
    if not isinstance(notes,list) or len(notes)!=len(source):raise ValueError(f"종료까지 모든 assistant 턴 {len(source)}개를 JSON 객체로 제출하세요")
    symbol_pattern = r"\b[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)+\b"
    known_symbols = set(re.findall(symbol_pattern, packed(whole(row))))
    out=copy.deepcopy(row);changes=0
    for msg in out["messages"]:
        if msg["role"]=="user":msg["content"]=question
    for (idx,old),new in zip(source,notes,strict=True):
        if not isinstance(new,dict) or set(new)!=set(old):raise ValueError(f"assistant 메시지 {idx}의 필드를 빠짐없이 작성하세요")
        comparable=copy.deepcopy(new)
        if isinstance(old.get("plan"),list):
            if not isinstance(comparable["plan"],list) or len(comparable["plan"])!=len(old["plan"]):raise ValueError("원 요구와 의존관계를 빠뜨렸습니다")
            for gold,task in zip(old["plan"],comparable["plan"],strict=True):
                if not isinstance(task,dict) or not isinstance(task.get("goal"),str):raise ValueError("각 요구에 완전한 목표가 필요합니다")
                before=gold["goal"].strip();after=task["goal"].strip()
                if not after:raise ValueError("조회 목표가 비어 있습니다")
                if set(re.findall(symbol_pattern, after)) - known_symbols:
                    raise ValueError("이 학습 문항에 제공한 도구·필드만 사용하세요")
                if after!=before:
                    if after.startswith(before) or after.endswith(before):raise ValueError("기존 목표에 문장을 덧붙였습니다. 전체 목표를 새로 작성하세요")
                    changes+=1
                task["goal"]=gold["goal"]
        if comparable!=old:raise ValueError(f"메시지 {idx}의 도구·인수·근거·의존관계·상태 갱신 또는 종료가 원천 정답과 다릅니다")
        out["messages"][idx]["content"]=packed(new)
    if not changes:raise ValueError("원 정답을 그대로 복사했습니다. 이 문항의 조회 목적과 판단을 전체 답안에 다시 작성하세요")
    from prompt_steps import binding_proof
    links,hidden=evidence_contract(row)
    plan={t["id"]:t for t in notes[0]["plan"]}
    if any(value in question or any(value in t["goal"] for t in plan.values()) for value in hidden):
        raise ValueError("질문이나 첫 계획에 이후 조회에서만 알 수 있는 실제 식별자를 넣었습니다")
    for link in links:
        task=plan[link["requirement"]]
        # source와 destination은 생성된 계획의 실제 after·tool 필드다. 이 문자열은 학습 데이터에 넣지 않는다.
        visible=" ".join([*task["after"],task["tool"],task["goal"]])
        binding_proof([{"id":task["id"],"text":visible}],[link])
    return out


def aggregate(log, cycle=None):
    totals = read(log / "review-ready.json")["verified_counts"]
    patterns = review_patterns(log, totals)
    from transition_retry import previous_regressions
    previous = previous_regressions(cycle) if cycle in (2, 3) else None
    if not patterns and not (previous and any(arm["observed"] for arm in previous["arms"])):
        raise ValueError("No verified development error supports a prompt change")
    summary = []
    for topic in sorted(patterns):
        # 증거에서 자유 텍스트, 도구명, 실제 ID, 인수를 다음 단계로 내보내지 않는다.
        behavior_counts = Counter()
        for item in patterns[topic]:
            obs = observations(item)
            behavior_counts[(obs["실패 행동"], tuple(obs["비교 행동"]), bool(obs["직전 빈 반환"]),
                             bool(obs["종료 뒤 미충족 요구"]))] += int(item["count"])
        summary.append({"type": TOPIC[topic], "verified_cases": int(totals[topic]),
                        "observed_patterns": [{"action": k[0], "peer_actions": list(k[1]), "prior_empty": k[2],
                                               "missing_at_end": k[3], "count": v}
                                              for k, v in sorted(behavior_counts.items())]})
    result = {"groups": summary}
    if previous:
        result["previous_cot"] = previous
    return result


def generalize_prompt(material):
    if "previous_cot" not in material:
        return GENERALIZE
    return GENERALIZE + "\n직전 CoT 실험에서 기존 승자가 맞히고 새 모델이 틀린 문항의 집계를 함께 검토한다. 같은 상태에서 실제로 갈린 행동과 대조군도 맞힌 경우를 우선한다. 회복된 문항의 올바른 행동을 보존할 적용 경계를 명시한다. 비교 가능한 단계가 없으면 실패 원인을 추측하지 않는다."


def general_text(value):
    text = grounded_text(value)
    if re.search(r"예를\s*들|예시|특정\s*회사|회사의\s*명칭|[A-Za-z0-9]", text):
        raise ValueError("특정 문항의 예시나 기호 없이 다른 업무에 적용할 판단을 한국어로 쓰세요")
    return text


def check_principles(value):
    if set(value) != {"principles"} or not isinstance(value["principles"], list) or not 1 <= len(value["principles"]) <= 2:
        raise ValueError("일반 원칙 한두 개를 제출하세요")
    for rule in value["principles"]:
        if not isinstance(rule, dict) or set(rule) != {"trigger", "check", "boundary"}:
            raise ValueError("조건, 판별법, 적용 경계를 작성하세요")
        for sentence in rule.values():
            general_text(sentence)


def check_method(value):
    if set(value) != {"steps"} or not isinstance(value["steps"], list) or not 2 <= len(value["steps"]) <= 6:
        raise ValueError("수정한 전체 방법을 두 단계 이상 여섯 단계 이하로 제출하세요")
    for sentence in value["steps"]:
        general_text(sentence)
    if len(set(value["steps"])) != len(value["steps"]):
        raise ValueError("판단 단계를 중복했습니다")


def initial_method(parent):
    match = re.fullmatch(r"c(\d+)-decision-(3[0-3])", parent)
    if match:
        path = revision(int(match[1])) / f"prompt-{match[2]}.json"
        prior = read(path)
        if prior.get("authoring_protocol") == PROTOCOL:
            return prior["method"]
    return METHOD


def system_for(method):
    return OUTPUT + "\n\n이번 학습 답안의 생성 방법\n" + method


def bind_receipt(receipt, system, material, output):
    if (not receipt.get("response_id") or receipt["material_sha256"] != data_digest(material)
            or receipt["response_sha256"] != data_digest(output) or receipt["system_sha256"] != data_digest(system)):
        raise ValueError("Teacher response, material and recorded generator no longer match")


def method_for(log, cycle, parent, slot):
    path = log / f"prompt-{slot}.json"
    if path.is_file():
        return read(path)
    before = initial_method(parent)
    if slot == 30:
        method, rewrite = before, None
    else:
        gp = log / "generalized-review.json"
        if not gp.is_file():
            inp = aggregate(log, cycle)
            value, receipt = ask(generalize_prompt(inp), inp, "generalize_observed_errors", check_principles, cycle, 2300)
            freeze(gp, {"aggregate": inp, "principles": value, "receipt": receipt})
        general = read(gp)
        source = {"previous_method": before, "focus": FOCUS[slot], "generalized_review": general["principles"]}
        value, receipt = ask(REWRITE, source, "rewrite_generation_method", check_method, [cycle, slot], 2300)
        method = "\n".join(value["steps"])
        if method == before:
            raise ValueError("Generator methods identical")
        rewrite = {"input": source, "output": value, "receipt": receipt, "general_review_sha256": digest(gp)}
    return freeze(path, {"authoring_protocol": PROTOCOL, "slot": slot, "prior_method": before, "method": method,
                         "system": system_for(method), "rewrite": rewrite, "judge_system": JUDGE,
                         "panel_sha256": read_panel(cycle)["panel_sha256"]})


def material_for(item):
    # 네 조건 공통. 문항 내용은 자신의 원본 지도 데이터에서만 추출한다.
    if set(item) != {"id", "row", "source_sha256"} or item["source_sha256"] != data_digest(item["row"]):
        raise ValueError("Foreign review fields or modified training source")
    return {"original_training_qa": whole(item["row"])}


def judge_input(material, answer, prompt):
    return {**material, "entire_generated_qa": answer, "generator_method": prompt["method"],
            "review_condition": "control" if prompt["slot"] == 30 else "treatment"}


def decision_evidence(value, answer, slot):
    if (set(value) != {"verdict", "reason", "turn", "quote", "application"} or value["verdict"] not in ("accept", "revise")
            or not isinstance(value["reason"], str) or not value["reason"].strip()):
        raise ValueError("근거를 포함한 심사 판정을 제출하세요")
    if value["verdict"] == "revise":
        return
    if (value["application"] not in (("control",) if slot == 30 else ("applied", "boundary"))
            or type(value["turn"]) is not int or not 1 <= value["turn"] <= len(answer["answers"])):
        raise ValueError("이번 조건에 맞는 판정과 실제 응답 번호를 제출하세요")
    quote = value["quote"]
    turn = answer["answers"][value["turn"] - 1]
    if not isinstance(quote, str) or len(quote.strip()) < 3 or quote not in packed(turn):
        raise ValueError("지정한 응답에서 실제 판단 문구를 그대로 인용하세요")
    if value["application"] == "applied" and not any(quote in task["goal"] for task in (turn.get("plan") or [])):
        raise ValueError("점검 기준 반영은 실제 계획의 목표 문구로 확인하세요")


def regenerate(item, prompt, retry):
    material = material_for(item)
    row = item["row"]
    judgments = []
    def check(answer):
        updated = reconstruct(row, answer, question_text(row))
        if prompt["slot"] != 30 and answer["answers"] == [v for _, v in steps(row)]:
            raise ValueError("판단을 원본과 구분할 수 없습니다")
        judge_material = judge_input(material, answer, prompt)
        decision, receipt = ask(JUDGE, judge_material, "review_complete_answer",
                                lambda v: decision_evidence(v, answer, prompt["slot"]),
                                [item["id"], data_digest(answer)], 1800)
        if decision["verdict"] == "revise":
            raise ValueError("이 학습 문항의 검수 의견 · " + decision["reason"][:320])
        judgments.append({"decision": decision, "receipt": receipt, "result_sha256": data_digest(updated)})
    answer, receipt = ask(prompt["system"], material, "regenerate_complete_qa", check,
                          [item["id"], retry[0]], budget=8192)
    return {"authoring_protocol": PROTOCOL, "source_sha256": item["source_sha256"], "answer": answer,
            "receipt": receipt, "judgment": judgments[-1], "result_digest": judgments[-1]["result_sha256"]}


def generate(cycle, parent, version, slot):
    from step_curriculum import fill
    from error_structure import enabled
    if enabled(cycle):
        from local_cot import generate as generate_local
        return generate_local(cycle,parent,version,slot)
    if not configured(cycle):
        raise ValueError("Inactive generation cycle")
    log = revision(cycle)
    items = stream(log / "full-qa-sources.jsonl.gz")
    dest = log / (version + "-ledger.jsonl.gz")
    if not dest.is_file():
        with units_db(cycle) as db, teacher(log, max_model_len=65536):
            prompt = method_for(log, cycle, parent, slot)
            results = fill(db, "generalized-qa-" + version, items, lambda item, retry: regenerate(item, prompt, retry))
        archive(dest, ({"id": key, **results[key]} for key in sorted(results)))
    verify(log, version, slot)


def verify(log, version, slot):
    from error_structure import PROTOCOL as local_protocol
    prompt = read(log/f"prompt-{slot}.json")
    if "editing_protocol" in prompt:
        import review_patch, reviewed_cot
        if (prompt["editing_protocol"] != review_patch.VERSION or
                prompt.get("prefix_protocol") != reviewed_cot.PROTOCOL or
                prompt.get("authoring_protocol",local_protocol) != local_protocol):
            raise ValueError("Inconsistent structural editing protocol markers")
        return review_patch.verify(log,version,slot)
    if prompt.get("authoring_protocol")==local_protocol:
        from local_cot import verify as verify_local
        return verify_local(log,version,slot)
    src = log / "full-qa-sources.jsonl.gz"
    ld = log / (version + "-ledger.jsonl.gz")
    pf = log / f"prompt-{slot}.json"
    items, rows, prompt = stream(src), stream(ld), read(pf)
    spec = read(log / "scenarios.json")
    cycle = int(version[1:3])
    membership = read_panel(cycle)
    if (spec["authoring_protocol"] != PROTOCOL or prompt["authoring_protocol"] != PROTOCOL
            or prompt["slot"] != slot or spec["archived_sources_sha256"] != digest(src)
            or spec["cases"] != membership["cases"] or spec["panel_sha256"] != membership["panel_sha256"]
            or prompt["panel_sha256"] != membership["panel_sha256"] or len(rows) != TARGET
            or [r["id"] for r in items] != [r["id"] for r in spec["cases"]]
            or {r["id"] for r in items} != {r["id"] for r in rows}):
        raise ValueError("Unbound sources or incomplete authoring ledger")
    before = initial_method(spec["parent"])
    expected = before
    if slot == 30:
        if prompt["rewrite"] is not None:
            raise ValueError("Unexpected feedback in control")
    else:
        gp = log / "generalized-review.json"
        general = read(gp)
        check_principles(general["principles"])
        inputs = aggregate(log, cycle)
        if inputs != general["aggregate"]:
            raise ValueError("Generalization no longer bound to verified evidence")
        bind_receipt(general["receipt"], generalize_prompt(inputs), inputs, general["principles"])
        source = {"previous_method": before, "focus": FOCUS[slot], "generalized_review": general["principles"]}
        rw = prompt["rewrite"]
        check_method(rw["output"])
        if rw["general_review_sha256"] != digest(gp) or rw["input"] != source:
            raise ValueError("Prompt rewrite lost its aggregate-only lineage")
        bind_receipt(rw["receipt"], REWRITE, source, rw["output"])
        expected = "\n".join(rw["output"]["steps"])
    if prompt["prior_method"] != before or prompt["method"] != expected or prompt["system"] != system_for(expected):
        raise ValueError("Actual generator does not use the selected method")
    by_id = {r["id"]: r for r in rows}
    applications = Counter()
    for item, fixed in zip(items, spec["cases"], strict=True):
        material = material_for(item)
        w = by_id[item["id"]]
        ans, judge = w["answer"], w["judgment"]
        if w["authoring_protocol"] != PROTOCOL or w["source_sha256"] != item["source_sha256"] or item["source_sha256"] != fixed["source_sha256"]:
            raise ValueError("Unattested training row")
        bind_receipt(w["receipt"], prompt["system"], material, ans)
        decision_evidence(judge["decision"], ans, slot)
        bind_receipt(judge["receipt"], JUDGE, judge_input(material, ans, prompt), judge["decision"])
        result = reconstruct(item["row"], ans, question_text(item["row"]))
        if judge["decision"]["verdict"] != "accept" or w["result_digest"] != data_digest(result) or judge["result_sha256"] != w["result_digest"]:
            raise ValueError("Unverified regenerated answer")
        applications[judge["decision"]["application"]] += 1
    return dict(authoring_protocol=PROTOCOL, independent_training_cases=TARGET, full_qa_regenerated=TARGET,
                applications=dict(applications), panel_sha256=membership["panel_sha256"], source_ledger_sha256=digest(src),
                generator_sha256=digest(pf), ledger_sha256=digest(ld))


if __name__ == "__main__":
    from cot_text import before_author
    before_author(int(sys.argv[1]),int(sys.argv[4]))
    generate(int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
