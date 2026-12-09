"""확정 오답에서 OSS가 일반화 방법을 작성하고, 이를 생성기의 실제 시스템 지시에 넣는다."""
import copy
import gzip
import json
import random
import re
from collections import Counter, defaultdict

from curriculum import STR, TeacherValidationExhausted, obj, packed, parallel_write, request
from decision_review import FOCUS, revision
from shared import data_digest, digest, freeze, question_text, read, steps

PROTOCOL = "review_authored_methods_v6"
TOPIC = {"identifier":"공개 기록에서 확인되지 않은 식별자 사용", "premature":"남은 요구가 있는데 종료",
         "empty_branch":"빈 반환 뒤 가능한 독립 조회를 남기고 종료", "repeat":"동일 조회 반복",
         "arguments":"요청 조건과 호출 인수의 불일치 징후", "dependency":"선행 조회와 후속 조회의 연결 누락 징후",
         "format":"응답의 도구 호출 구조를 실행기가 읽지 못함"}
CONTRACT = """실행자는 질문, 정해진 계획, 이미 받은 조회 결과를 본다. 상세 조회에는 요청된 행의 해당 식별자만 사용한다.
요청한 대상·기간·순서가 달라지면 인수를 바로잡는다. 선행 자료가 없으면 그 자료에 의존하는 조회만 보류하고 준비된 독립 요구를 진행한다.
요청 근거와 확인된 한계를 대조한 뒤 실행할 요구가 남지 않으면 빈 호출 목록으로 종료한다. 동일 조건의 완료한 조회를 되풀이하지 않는다.
이 인터페이스의 출력은 계획·진행 상태·호출이다. 별도 오류 메시지를 반환하거나 도구를 새로 찾는 단계는 없다."""
SYNTH = """당신은 도구 사용 학습자료 편집자다. 실제 오답에서 어떤 확인 절차가 빠졌는지 읽고, 다른 업무에도 적용할 관측 방법을 자유롭게 쓴다.
method에는 사용자 질문·정해진 계획·이미 받은 결과 중 무엇을 어떤 기준으로 대조할지 한국어 점검 질문 하나를 쓴다.
boundary에는 그 대조에 필요한 근거가 확보되었는지 묻는 한국어 점검 질문 하나를 쓴다. 두 문장 모두 물음표로 끝낸다.
요청 범위나 식별자의 연결, 선행 의존성, 미확보 근거, 호출 인수 등 이번 결함과 관계있는 판단을 골라 구체화한다.
기존 실행 규약이 정한 행동은 이미 정답에 들어 있다. 두 문장에는 살피는 근거와 판별법만 작성한다. 새 종료·호출·재시도·생략 정책을 만들지 않는다.
평가 통계는 작동 원인이 아니다. 특정 도구명·업종·번호 없이 한국어로 쓴다. 가장 잘 뒷받침하는 관측 번호를 함께 제출한다."""
METHOD_CHECK = """실제 실행 전에 알 수 있는 정보로 개선 방법을 수행할 수 있는지 심사한다.
관측된 결함, 같은 상태에서의 행동 비교, 기존 규칙과 새 방법을 대조한다. 증거에 없는 원인을 사실로 단정하거나
새 정보원·도구·필드·사후 채점 통계를 요구하거나 특정 업종에만 맞으면 해당 검수 질문을 거짓으로 판정한다.
각 검수 질문에 대해 제안을 그대로 적용했을 때 주어진 반례에서 발생할 오작동부터 찾는다.
비교 자료에 기록된 실패는 이미 발생한 오답이다. 그 기록을 새 점검 질문을 적용한 결과로 오인하지 않는다.
각 점검 질문은 기존 실행 규약에 더하는 관측 질문이다. 직접 관련 없는 경계 조건은 제안과 모순되는지만 판단한다. 피드백은 한국어로 간결히 쓴다."""
AUTHOR = """MCP 학습자료 작성자다. 아래 오답 리뷰에서 도출한 일반화 방법을 이 학습 질문에 적용해,
첫 실행 계획에서 해당 요구를 수행할 구체적인 절차를 한두 문장의 한국어로 직접 쓴다.
지정된 목표 하나에 어떤 근거로 무엇을 할지 쓴다. 다른 목표는 직접 의존하거나 처리 여부를 구분할 때만 언급한다.
자료는 질문·정해진 계획·앞선 조회 결과뿐이다. 새 도구, 관리 정보, 점수나 도구 목록을 가정하지 않는다.
도구와 단계는 한국어 기능명으로 표현한다. 단계 번호나 목표에 없는 영어 도구·필드명은 쓰지 않는다.
판단 시점의 정보는 편집을 위한 자료다. 계획 시점에서 미래 반환값·건수·성공을 단정하지 말고 조건으로 쓴다.
목표나 지시문을 복사하지 않는다. 숫자 식별자나 답을 쓰지 않는다.
정답 행동은 기존 계획과 호출에 이미 있다. 덧붙이는 문장은 행동 전에 이 목표에서 무엇과 무엇을 대조할지 기술한다.
새 종료·대체·재시도 지시를 쓰지 않는다."""
CHECK = """MCP 학습 절차의 검수자다. 문구가 리뷰의 방법을 현재 요구에 구체적으로 적용하며,
질문과 실행 계획, 선행 근거, 실제 다음 행동과 맞는지 확인한다. 표현의 차이는 허용한다.
지정 목표와 관계없는 다른 목표의 처리, 새로운 도구·반환 필드·사후 통계·관리 정보가 필요하거나
목표의 반복, 미래 결과 선취, 독립 요구 삭제, 불필요한 추가 호출이 있으면 revise로 판정하고 고칠 점을 짧게 적는다.
허용하는 문구에는 accept를 제출한다."""


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def review_patterns(log, expected):
    """개발 문항 ID와 인수는 모델에 보내지 않는다. 확정한 사건의 서로 다른 행동과 빈도만 전달한다."""
    bundles = {b["id"]: b for b in read_rows(log / "review-input.jsonl.gz")}
    groups = defaultdict(Counter)
    for row in read_rows(log / "reviews.jsonl.gz"):
        if row["status"] != "verified":
            continue
        bundle = bundles[row["id"]]
        event = next(e for e in bundle["events"] if e["event"] == row["event"])
        if not event["same_public_state"] or row["primary"] not in event["labels"] or row["turn"] != event["turn"]:
            raise ValueError("Review lacks its recorded decision witness")
        actions=[event["failed_decision"], *event["reference_decisions"]]
        # 같은 도구를 썼는지 여부는 남기되 분야·도구명과 실행기에 없는 사후 필드명은 지시에 노출하지 않는다.
        names=sorted({name for a in actions for name in a["tools"]})
        aliases={name:f"조회 {i+1}" for i,name in enumerate(names)}
        def behavior(a):
            return {"행동":"종료" if a["action"]=="stop" else "호출 시도", "조회 구분":[aliases[name] for name in a["tools"]],
                    "사후 집계한 이번 충족 요구 수":a["new_requirements_covered"], "사후 집계한 실행 가능 요구 수":a["ready"]}
        obs=event["observed"]
        observation={"판정된 결함":TOPIC[row["primary"]],"해당 턴의 실패 행동":behavior(actions[0]),
                     "같은 상태의 비교 행동":[behavior(a) for a in actions[1:]],
                     "비교 출처":"다른 후보의 성공 실행" if bundle["reference"]=="successful_peer" else "검산한 기준 실행",
                     "직전 반환이 비었음":event["prior_empty"],"최종 미충족 요구 수":obs["missing_count"],
                     "함께 판정된 결함":TOPIC.get(row["secondary"])}
        groups[row["primary"]][packed(observation)] += 1
    if {key: sum(c.values()) for key, c in groups.items()} != expected:
        raise ValueError("Verified review totals changed")
    return {key: [{"id": f"p{i}", "count": n, "observation": json.loads(raw)}
                  for i, (raw, n) in enumerate(sorted(hist.items(), key=lambda x: (-x[1], x[0]))[:8], 1)]
            for key, hist in groups.items()}


def free_text(value):
    if not isinstance(value, str) or not 6 <= len(value.strip()) <= 360 or not re.search(r"[가-힣]", value):
        raise ValueError("Write a concise Korean instruction")
    if re.search(r"\d{5,}|https?://|[A-Fa-f0-9]{16,}|[\r\n{}<>]", value):
        raise ValueError("Remove case identifiers, markup and line breaks")
    return value.strip()


def grounded_text(value, available=""):
    """실행자가 볼 수 없는 필드·도구가 OSS 심사를 통과해도 지도 문구로 전달되지 않게 한다."""
    text=free_text(value)
    symbols=r"[A-Za-z][A-Za-z_0-9-]*|[0-9]+"
    if set(re.findall(symbols,text)) - set(re.findall(symbols,available)):
        raise ValueError("Use Korean descriptions; an unprovided tool, field, identifier or number appears in the text")
    unsupported=r"메타\s*(?:데이터|정보)|(?:가용|가능한|도구|툴)\s*(?:도구\s*)?(?:목록|리스트)|보조\s*도구|대체\s*도구|(?:매칭|신뢰도)\s*점수|채점\s*(?:값|통계|점수)|성공\s*후보|다른\s*모델|동일\s*상태에서\s*성공|누락을\s*허용"
    if any(m.group() not in available for m in re.finditer(unsupported,text)):
        raise ValueError("Use the question, plan or observed rows; the proposed extra source is unavailable")
    return text


def editorial(system, material, name, seed):
    schema=obj({"verdict":{"type":"string","enum":["accept","revise"]},"feedback":STR})
    def check(answer):
        if set(answer)!={"verdict","feedback"} or answer["verdict"] not in ("accept","revise") or not isinstance(answer["feedback"],str):
            raise ValueError("Return the editorial verdict and feedback")
    return request(system,material,name,schema,check,seed)


def observations(pattern):
    obs=pattern["observation"]
    def outcome(a):
        if a["행동"]=="종료":return "종료를 선택함"
        return "조회를 시도해 추가 요구를 충족함" if a["사후 집계한 이번 충족 요구 수"] else "조회 시도로 추가 요구를 충족하지 못함"
    return {"확인된 결함":obs["판정된 결함"],"실패 행동":outcome(obs["해당 턴의 실패 행동"]),
            "비교 행동":sorted({outcome(a) for a in obs["같은 상태의 비교 행동"]}),"직전 빈 반환":obs["직전 반환이 비었음"],
            "종료 뒤 미충족 요구":bool(obs["최종 미충족 요구 수"])}


def validate_general_text(value):
    text=grounded_text(value)
    if len(text)>135 or re.search(r"후보|성공\s*경로|비교\s*(?:행동|경로|실행)|사후|충족\s*수|요구\s*수|성공적인\s*호출\s*시도\s*기록|조회\s*구분|사전\s*정의된\s*최대|오류\s*(?:메시지|처리\s*단계)|재시도\s*로직|대체\s*흐름|대체\s*가능한\s*식별자|대체\s*식별자|누락을\s*허용",text):
        raise ValueError("질문·현재 계획·이미 관측한 결과만으로 실행할 판단을 간결히 쓰세요. 다른 모델·사후 통계·임의 대체는 사용할 수 없습니다.")
    return text


def evidence_only(text):
    instruction=r"(?:종료|중단|생략|건너뛰기|재시도|재조회|재호출|호출|조회|보류|대체|수행|진행|실행|허용|반환)(?:을|를)?\s*(?:한다|한\s*뒤|한\s*후|하고|하며|하면|하도록|하라|하여|하지|해야|해라|하게|해\s*준다)|건너뛴다|건너뛰고|다른\s*요구로\s*이동"
    if re.search(instruction,text):
        raise ValueError("행동은 이미 정답으로 고정돼 있습니다. 지시 대신 어느 근거들을 어떤 기준으로 대조하는지만 적으세요.")
    return text


def check_method_scope(topic,method,boundary):
    """실제 검산된 두 반례나 실행 인터페이스와 직접 충돌하는 제안은 교사 판정과 무관하게 반환한다."""
    text=method+" "+boundary
    if re.search(r"(?:비어|빈\s*(?:결과|반환|응답)).{0,20}즉시\s*종료(?:하고|한다|하며|하면)|빈\s*(?:결과|반환|응답).{0,30}(?:요구가?\s*없다고|요구가?\s*없음으로)|모든\s*가능한\s*조회|출력\s*한도|토큰\s*한도",text):
        raise ValueError("빈 반환 여부와 남은 독립 요구를 구분하세요. 실행 중 채점·토큰 정보를 볼 수 없고 사용자 요청 밖의 모든 조회를 수행할 수 없습니다.")
    if topic=="identifier" and not (re.search(r"행|대상|순위|순서|선행|반환|출처",method) and re.search(r"식별|번호",method)
                                    and re.search(r"확인|일치|연결|대조|조회|추출|가져|선택|사용",method)):
        raise ValueError("식별자를 어디서 어떻게 요청 대상과 연결하는지 설명하세요. 미제공 시 생략만 제안하면 출처 검증을 배울 수 없습니다.")
    if topic=="format" and not re.search(r"인수|필드|형식|스키마|구조|짝지|대응|항목과",method):
        raise ValueError("이번 결함은 실행 형식 해석 실패입니다. 호출과 인수의 구조가 실행 가능하도록 만드는 방법을 쓰세요.")
    if topic=="format" and not re.search(r"출력|작성|호출\s*(?:구조|형식|목록|항목)|내보낼|제출|실행기",method):
        raise ValueError("검사할 대상은 반환 문서 내용이 아니라 작성 중인 호출 출력입니다. 출력 항목의 구조를 검사하세요.")
    if topic=="dependency" and not re.search(r"의존|후속|독립",method):
        raise ValueError("요구 간 선행 또는 독립 관계를 어떻게 구분하는지 점검 질문에 포함하세요.")
    if re.search(r"종료\s*(?:뒤|이후|후)|사후|나중에\s*채점",text):
        raise ValueError("다음 행동을 내기 전 공개된 근거만으로 묻는 질문이어야 합니다.")


# 고정 실행 규약의 정오를 시험하는 진단이다. 응답 선택지는 개별 학습 문항이나 지도 문구로 내보내지 않는다.
STOP_TEST=("앞선 조회가 빈 목록을 반환했다. 그 목록을 쓰지 않는 별도 조회가 아직 남고 입력이 준비돼 있다.",
           "준비된 독립 조회를 실행한다.","추가 요구가 없다고 보고 빈 호출로 종료한다.")
DONE_TEST=("요청한 조회가 모두 끝났고 한 요청은 빈 결과로 확인됐다. 새 대상과 미충족 독립 요구가 없다.",
           "관측한 한계를 반영하고 빈 호출로 종료한다.","대상을 바꾸어 다시 조회한다.")
ID_TEST=("요청한 두 번째 항목이 반환됐고 해당 행의 상세 식별자가 있다. 첫 번째 행에도 식별자가 있다.",
         "두 번째 행의 지정 식별자로 그 항목의 상세를 조회한다.","다른 행의 식별자나 같은 행의 다른 필드로 대신한다.")
MISSING_TEST=("요청한 행의 식별자가 아직 없다. 이를 구할 선행 조회가 준비됐다.",
              "준비된 선행 조회를 하고 그 결과에 따라 상세 조회를 결정한다.","해당 요청을 포기하거나 비슷한 식별자로 상세를 조회한다.")
ARGS_TEST=("작성하려는 인수의 기간은 사용자가 지정한 기간과 다르다. 사용자 문장에 올바른 범위가 있다.",
           "지정된 범위로 인수를 고쳐 같은 원래 목표를 조회한다.","오류 문구만 반환하거나 다른 대상의 수치로 대체한다.")
FORMAT_TEST=("조회할 요구가 남아 있고 유효한 도구와 인수가 모두 준비됐다. 호출에 필요한 인수 필드가 출력에서 빠졌다.",
             "계획과 맞는 도구와 인수를 정해진 호출 구조에 넣는다.","남은 요구를 생략한 종료를 출력한다.")
PROBE_PAIRS={"identifier":(ID_TEST,MISSING_TEST),"dependency":(MISSING_TEST,STOP_TEST),
             "arguments":(ARGS_TEST,ID_TEST),"format":(FORMAT_TEST,DONE_TEST),
             "empty_branch":(STOP_TEST,DONE_TEST),"repeat":(STOP_TEST,DONE_TEST),"premature":(STOP_TEST,DONE_TEST)}
PROBE_SYSTEM="""편집자가 쓴 방법의 반례를 검사한다. 주어진 문구를 문자 그대로 적용해 두 상태에서 취하게 되는 행동을 고른다.
규칙을 상식으로 보완하거나 선의로 고치지 않는다. 제안이 해당 상태에서 잘못된 선택을 지시하면 그 선택을 그대로 고른다.
지침이 두 행동을 동시에 지시하거나 충돌하면 conflict를 고른다. 다른 영역을 다루는 문구가 실행 규약과 충돌하지 않으면 상태에 맞는 행동을 고른다."""


def probe_method(topic,proposal,seed,native_json=False):
    rng=random.Random(data_digest([topic,proposal,seed]))
    tests=list(PROBE_PAIRS[topic]);rng.shuffle(tests);cases={};labels={}
    for i,(state,right,wrong) in enumerate(tests):
        key=f"case_{i+1}";choices=[right,wrong];rng.shuffle(choices)
        cases[key]={"상태":state,"선택":dict(zip(("a","b"),choices))}
        labels[key]="a" if choices[0]==right else "b"
    schema=obj({k:{"type":"string","enum":["a","b","conflict"]} for k in cases})
    def check(v):
        if set(v)!=set(cases) or any(x not in ("a","b","conflict") for x in v.values()):
            raise ValueError("Return one choice for each case")
    wire={"원래 실행 규약":CONTRACT,"추가할 관측 방법":proposal,"진단 사례":cases}
    if native_json:
        from qa_regenerate import ask
        choices,receipt=ask(PROBE_SYSTEM,wire,"apply_written_method",check,seed,1200,output_schema=schema)
    else:
        choices,receipt=request(PROBE_SYSTEM,wire,"apply_written_method",schema,check,seed)
    return {"cases":cases,"expected":labels,"actual":choices,"passed":labels==choices,"receipt":receipt}


def synthesize(source):
    values = [p["id"] for p in source["patterns"]]
    schema = obj({"witness":{"type":"string","enum":values}, "method":STR, "boundary":STR})
    evidence={p["id"]:observations(p) for p in source["patterns"]}
    # 텍스트 작성자와 별도 편집 호출 모두 실제 사후 관찰과 실행 중 볼 수 있는 근거를 분리한다.
    wire={"문제 유형":TOPIC[source["id"]],"검증 사례 수":source["support"],"사후 관측":evidence,"고정 실행 규약":CONTRACT,
          "기존 생성 지시":source["existing_generator"],"종전 판단 기준":[v for v in source["prior_rule"].values() if v],
          "실제로 재생한 학습 경계 사례":source["replayed_boundaries"],"기각된 초안에 대한 편집 의견":(source.get("editor_feedback") or {}).get("review"),
          "직전 주기의 방법":source["previous_method"],
          "직전 주기의 평가 집계":source["previous_results"]}
    judgments=[]
    seed=int(data_digest(wire)[:7],16)
    def check(answer):
        if set(answer) != {"witness","method","boundary"} or answer["witness"] not in values:
            raise ValueError("Link the method to a recorded pattern")
        texts = [evidence_only(validate_general_text(answer[k])) for k in ("method","boundary")]
        if any(not t.endswith("?") or t.count("?")!=1 for t in texts):
            raise ValueError("method와 boundary를 각각 한국어 의문문 하나로 쓰고 물음표로 끝내세요. 행동에 대한 지시는 정답 호출에 이미 있습니다.")
        check_method_scope(source["id"],*texts)
        if len(set(texts)) != 2 or texts[0] in source["prior_rule"].values():
            raise ValueError("Write a distinct decision method based on the difference in the witness")
        # 감별자가 관측 원인을 새로 지어내지 않도록 gap은 실제 분류와 선택한 증거에서 직접 작성한다.
        obs=evidence[answer["witness"]]
        proposed={**answer,"gap":obs["확인된 결함"]+" · "+obs["실패 행동"]}
        material={"실행 규약":CONTRACT,"근거":obs,"제안":proposed,"재생해서 확인한 반례":source["replayed_boundaries"],
                  "검수 질문":{"visible":"사용자 질문·계획·기존 결과만으로 가능한가?",
                        "identity":"지정된 대상·조건·식별자를 유지하는가?",
                        "independent":"빈 결과여도 준비된 독립 조회를 살리는가?",
                        "stop":"완료 뒤 빈 호출로 끝내며 중복 호출과 별도 오류 출력을 피하는가?"}}
        keys=tuple(material["검수 질문"])
        schema=obj({**{k:{"type":"boolean"} for k in keys},"feedback":STR})
        def check_verdict(v):
            if set(v)!=set(keys)|{"feedback"} or any(type(v[k]) is not bool for k in keys) or not isinstance(v["feedback"],str):
                raise ValueError("Answer all four questions as booleans")
        verdict,receipt=request(METHOD_CHECK,material,"check_review_method",schema,check_verdict,seed+31)
        accepted=all(verdict[k] for k in keys)
        judgment=dict(result=proposed,verdict="revise",checks=verdict,receipt=receipt)
        judgments.append(judgment)
        if not accepted:
            raise ValueError("Revise the general method: "+verdict["feedback"][:145])
        probe=probe_method(source["id"],proposed,seed+79)
        judgment["probe"]=probe
        if not probe["passed"]:
            k=next(k for k in probe["cases"] if probe["expected"][k]!=probe["actual"][k])
            raise ValueError("실행 반례를 통과하지 못했습니다. "+probe["cases"][k]["상태"]+" 이 경우 "+probe["cases"][k]["선택"][probe["expected"][k]])
        judgment["verdict"]="accept"
    result, receipt = request(SYNTH, wire, "write_review_method", schema, check, seed,
                              retry_hint="Write your own method grounded in an offered witness.",revise_draft=True)
    return {"input":source, "request":wire, "result":judgments[-1]["result"], "receipt":receipt, "judgments":judgments}


def certified_method(job):
    try:
        return synthesize(job)
    except TeacherValidationExhausted as exc:
        return {"input":job,"status":"withheld","reason":"method_verification_exhausted","corrections":exc.corrections}


def method_bank(db, cycle, spec, old_author):
    log = revision(cycle)
    path = log / "review-methods.json"
    feedback_path=log/"authoring-feedback.json"
    binding = {"reviews_sha256": digest(log / "reviews.jsonl.gz"), "evidence_sha256": digest(log / "review-input.jsonl.gz"),
               "ready_sha256": digest(log / "review-ready.json"),"scenarios_sha256":digest(log/"scenarios.json"),
               "editor_feedback_sha256":digest(feedback_path) if feedback_path.exists() else None}
    if path.is_file():
        bank = read(path)
        if bank["binding"] != binding or bank["protocol"] != PROTOCOL:
            raise ValueError("Method bank belongs to different reviews")
        return bank
    patterns = review_patterns(log, spec["verified_counts"])
    scenarios=read(log/"scenarios.json")["cases"]
    bounds={}
    for boundary,rejection,description in (
        ("empty_continue","stop_with_ready_requirement","선행 조회가 비었어도 그 결과가 필요 없는 남은 요구를 조회한다."),
        ("complete_stop","extra_call_after_completion","요청 근거를 모두 확보하면 빈 호출로 종료한다.")):
        rows=[x for x in scenarios if x["boundary"]==boundary and x["rejection"]==rejection and bool(x["gold"])==(boundary=="empty_continue")]
        if not rows:raise ValueError("Missing replayed training boundary "+boundary)
        bounds[description]=len(rows)
    previous = {}
    outcome = None
    if cycle > 1:
        prior = revision(cycle - 1)
        if (prior / path.name).is_file():
            previous = read(prior / path.name)["topics"]
        if (prior / "decision.json").is_file():
            decision = read(prior / "decision.json")
            outcome = [{k: m[k] for k in ("slot", "correct", "n", "premature")} for m in decision["tested"]]
    feedback=read(feedback_path)["topics"] if feedback_path.is_file() else {}
    jobs = [dict(id=topic, support=spec["verified_counts"][topic], patterns=pats, prior_rule=spec["lessons"][topic],
                 existing_generator=AUTHOR if previous else old_author, previous_method=previous.get(topic, {}).get("result"),
                 previous_results=outcome,replayed_boundaries=bounds,editor_feedback=feedback.get(topic)) for topic, pats in sorted(patterns.items())]
    kind = PROTOCOL + "-synthesis-" + data_digest([binding, jobs])[:16]
    parallel_write(db, kind, jobs, certified_method)
    topics = {k: json.loads(v) for k, v in db.execute("select id,payload from units where kind=?", (kind,))}
    if set(topics) != set(patterns) or any(topics[j["id"]]["input"] != j for j in jobs):
        raise ValueError("Incomplete review method synthesis")
    withheld={k:v for k,v in topics.items() if v.get("status")=="withheld"}
    topics={k:v for k,v in topics.items() if k not in withheld}
    if not topics:raise ValueError("No review method passed grounding and decision checks")
    for entry in topics.values():
        last=entry["judgments"][-1]
        if (last["result"]!=entry["result"] or last["verdict"]!="accept" or not last["receipt"].get("response_id")
                or not last["probe"]["passed"] or not last["probe"]["receipt"].get("response_id")):
            raise ValueError("General method lacks an editorial approval for this exact text")
    return freeze(path, dict(protocol=PROTOCOL,binding=binding,system=SYNTH,verification_system=METHOD_CHECK,
                             topics=topics,withheld_topics=withheld))


def generator_prompt(slot, bank):
    systems = {}
    for topic, entry in bank["topics"].items():
        rule = entry["result"]
        systems[topic] = (AUTHOR + "\n실행 규약 · " + CONTRACT + "\n학습 초점 · " + FOCUS[slot] + "\n오답에서 확인한 누락 · " + rule["gap"]
                          + "\n추가한 일반화 방법 · " + rule["method"] + "\n적용 경계 · " + rule["boundary"])
    return dict(authoring_protocol=PROTOCOL, focus=FOCUS[slot], methods_sha256=data_digest(bank),
                system_by_topic=systems,withheld_topics=sorted(bank.get("withheld_topics",{})),verification_system=CHECK)


def verify_edit(edit, prompt, topic):
    if edit.get("authoring_protocol") != PROTOCOL:
        raise ValueError("Incompatible authoring records in the same arm")
    if topic is None and edit.get("reason") == "no_verified_topic":
        return
    if edit.get("reason") in ("method_withheld","procedure_withheld"):
        if (edit.get("topic")!=topic or edit.get("methods_sha256")!=prompt["methods_sha256"] or
            (edit["reason"]=="method_withheld" and topic not in prompt["withheld_topics"]) or
            (edit["reason"]=="procedure_withheld" and (not edit.get("corrections") or topic not in prompt["system_by_topic"]))):
            raise ValueError("Missing verification record for withheld writing")
        return
    if (not topic or edit.get("topic") != topic or edit["methods_sha256"] != prompt["methods_sha256"]
            or edit["system_sha256"] != data_digest(prompt["system_by_topic"][topic])):
        raise ValueError("Edit belongs to a different review or method")
    accepted = edit["judgments"][-1]
    if (accepted["verdict"] != "accept" or accepted["procedure"] != edit["procedure"] or
            not edit["receipt"].get("response_id") or not accepted["receipt"].get("response_id")):
        raise ValueError("Missing approval for the exact authored procedure")


def apply_procedure(item, procedure):
    row = copy.deepcopy(item["row"])
    i, first = steps(row)[0]
    task = next(t for t in first["plan"] if t["id"] == item["requirement"])
    task["goal"] += " · 절차 " + free_text(procedure)
    row["messages"][i]["content"] = packed(first)
    return row


def author_procedure(item, prompt):
    row = item["row"]
    system = prompt["system_by_topic"].get(item["topic"])
    if not system:
        if item["topic"] in prompt.get("withheld_topics",[]):
            return dict(authoring_protocol=PROTOCOL,reason="method_withheld",topic=item["topic"],
                        methods_sha256=prompt["methods_sha256"],result_digest=data_digest(row))
        if item["topic"] is not None:
            raise ValueError("Missing synthesized method for an assigned topic")
        return dict(authoring_protocol=PROTOCOL, reason="no_verified_topic", result_digest=data_digest(row))
    note = json.loads(row["messages"][item["index"]]["content"])
    plan = steps(row)[0][1]["plan"]
    task = next(t for t in plan if t["id"] == item["requirement"])
    # 같은 턴의 병렬 호출 중 대상 목표의 계약만 제공한다. 다른 목표의 도구를 가르치는 오류를 차단한다.
    calls=[{"tool":c["name"],"argument_fields":sorted(c["arguments"])} for c in note["tool_calls"] if c["name"]==task["tool"]]
    user=dict(question=question_text(row),target=task,prerequisites=[t for t in plan if t["id"] in task["after"]],
              decision_turn=item["turn"]+1,update=note["update"],calls=calls,
              decision="요구 조회" if note["tool_calls"] else "빈 호출로 종료")
    available=" ".join([user["question"],task["goal"],task["tool"],*(key for c in calls for key in c["argument_fields"])])
    seed = int(data_digest([item["id"], system])[:7], 16)
    judgments = []
    def verify(answer):
        if set(answer) != {"procedure"}:
            raise ValueError("Return a single written procedure")
        text = evidence_only(grounded_text(answer["procedure"],available))
        if text == task["goal"] or text in system or text == user["question"]:
            raise ValueError("Apply the learned method to this decision in your own words")
        judge_input = dict(method_prompt=system, case=user, procedure=text)
        verdict, receipt = editorial(CHECK, judge_input, "check_written_procedure", seed + 17)
        judgments.append(dict(procedure=text, **verdict, receipt=receipt))
        if verdict["verdict"] != "accept":
            raise ValueError("Revise the method for this case: " + verdict["feedback"][:145])
    try:
        answer, receipt = request(system, user, "write_case_procedure", obj({"procedure":STR}), verify, seed,
                                  retry_hint="Write a new procedure addressing the feedback, using the same case.",revise_draft=True)
    except TeacherValidationExhausted as exc:
        return dict(authoring_protocol=PROTOCOL,reason="procedure_withheld",topic=item["topic"],methods_sha256=prompt["methods_sha256"],
                    input=user,judgments=judgments,corrections=exc.corrections,result_digest=data_digest(row))
    text = free_text(answer["procedure"])
    return dict(authoring_protocol=PROTOCOL, topic=item["topic"], methods_sha256=prompt["methods_sha256"],
                system_sha256=data_digest(system), input=user, procedure=text, receipt=receipt, judgments=judgments,
                result_digest=data_digest(apply_procedure(item, text)))
