"""첫 계획의 공개 근거와 후속 결정 직전의 관측을 나눈다. 실행용 JSON에는 필드를 추가하지 않는다."""
import copy
import json
import re

from curriculum import obj
from local_cot import apply, edited_text, goal_of
from shared import data_digest, pointer, steps
from structure_panel import opportunities


def decision_choices(row, case):
    _, possible = opportunities(row)
    matches = possible.get((case["topic"], case["phase"]), [])
    if case["target"] not in matches:
        raise ValueError("Original no longer exhibits the selected error opportunity")
    return [case["target"], *[m for m in matches if m != case["target"]]]


def plan_prefix(row, case):
    """첫 계획 이전의 질문과 작성 중인 원래 요구 목록만 사용한다. 이후 실행 통계·이력은 참조하지 않는다."""
    first = row["supervised_message_indices"][0]
    messages = row["messages"]
    note = json.loads(messages[first]["content"])
    question_messages = [(i,m["content"]) for i,m in enumerate(messages[:first]) if m["role"] == "user"]
    if not question_messages:
        raise ValueError("Missing public user request")
    evidence = {}
    for i, question in question_messages:
        for j, match in enumerate(re.finditer(r"[^\n]+?(?:[.!?。](?=\s|$)|\n|$)",question)):
            if match.group().strip():
                evidence[f"q{i}_{j}"] = {"kind":"user_request","message":i,"field":"/content",
                    "start":match.start(),"end":match.end(),"text":match.group(),"json_type":"string"}
    for i, task in enumerate(note["plan"]):
        evidence[task["id"]] = {"kind":"planned_requirement","message":first,"field":f"/plan/{i}/goal",
            "text":task["goal"],"json_type":"string","tool":task["tool"],"after":task["after"]}
    rid=case["target"]["requirement"]
    if rid not in evidence:raise ValueError("Missing planned requirement")
    return {"question":"\n".join(q for _,q in question_messages),"planned_requirement":rid,
            "first_plan_message":first,"sources":evidence}


def removable_spans(text):
    """위치는 코드가 계산한다. 모델은 실제 원문의 부연·중복 구절을 번호로 선택한다."""
    spans=set()
    for match in re.finditer(r"\s*\([^()]{4,}\)|(?<=[.!?])\s+[^.!?]+[.!?]?",text):
        spans.add(match.span())
    for match in re.finditer(r"(?P<part>\S+(?:\s+\S+){1,5})\s+(?P=part)(?=\s|$)",text):
        spans.add((match.end("part"),match.end()))
    options={}
    for start,end in sorted(spans):
        op={"op":"delete","start":start,"text":text[start:end]}
        try:edited_text(text,[op])
        except ValueError:continue
        options[f"d{len(options)+1}"]=op
    return options


def schema(prefix):
    old=prefix["sources"][prefix["planned_requirement"]]["text"]
    return obj({"addition":{"type":"string"},"remove":{"type":"string","enum":["keep",*removable_spans(old)]},
        "sources":{"type":"array","items":{"type":"string","enum":list(prefix["sources"])},"minItems":1,"maxItems":3}})


def writer_wire(prefix, lesson, repair):
    old=prefix["sources"][prefix["planned_requirement"]]["text"]
    return {"public_plan":prefix,"review_based_improvement":lesson,
            "deletion_options":{k:v["text"] for k,v in removable_spans(old).items()},"revision_request":repair}


# 확정된 과거 결과·현 시점의 미완료 수·자료형 단정은 관측 전 계획에 실을 수 없다.
PAST = re.compile(r"확인(?:하였|했|되었|됐|됐다|되었다)|(?:반환|조회|제공|수집|캡처|확보|관측)(?:이 |가 |을 |를 )?(?:되었|됐|되[어었]서?|되지\s*않아|했|하였|하였다|했다)"
                  r"|(?:현재|지금)[^.!?]{0,100}(?:남아|남았|미완료|완료되|수행되지)"
                  r"|(?:아직|이미)[^.!?]{0,48}(?:남아\s*있|수행되지\s*않았|확인되었|완료했다)"
                  r"|(?:값|결과|내용|자료|집계|필드|데이터)(?:이|가|은|는)?\s*(?:존재하지\s*않|제공되지\s*않|비어\s*있|없)(?:아|어|다|으며|으므로|습니다|음)"
                  r"|(?:반환|검색|조회|뉴스|특허|논문)\s*(?:결과|목록)?\s*(?:가|는|은|이)?\s*\d+\s*(?:건|편|개)(?:이다|이었다|이므로|으로\s*(?:나왔|반환))"
                  r"|(?:키워드|필드|결과|값)(?:가|는|은|이)?\s*(?:빈\s*배열|빈\s*문자열|null|\[\s*\])(?:이다|이었다|이므로|입니다)"
                  r"|(?:빈\s*배열|빈\s*문자열|null|\[\s*\])[^.!?]{0,24}(?:로\s*(?:반환되|확인되)|이었|이었다)",re.I)


def plan_language(text):
    if PAST.search(text):
        raise ValueError("temporal: 관측 결과·현재 잔여 상태를 단정하지 말고 질문의 조건과 근거 출처의 관계를 쓰세요")


def compile_proposal(prefix, raw):
    from cot_text import validate_change
    if not isinstance(raw,dict) or set(raw)!={"addition","remove","sources"}:
        raise ValueError("format: addition, remove, sources를 제출하세요")
    old=prefix["sources"][prefix["planned_requirement"]]["text"]
    refs=raw["sources"]
    if not isinstance(refs,list) or not 1<=len(refs)<=3 or not all(isinstance(k,str) and k in prefix["sources"] for k in refs) or len(set(refs))!=len(refs):
        raise ValueError("sources: 실제 공개 근거 번호를 선택하세요")
    if refs==[prefix["planned_requirement"]]:
        raise ValueError("sources: 목표 원문 외에 직접 연결되는 질문이나 선행 요구도 고르세요")
    if not isinstance(raw["addition"],str):raise ValueError("format: 추가가 없으면 빈 문자열을 쓰세요")
    addition=raw["addition"].strip()
    if len(addition)>240:raise ValueError("scope: 해당 판단 하나에 필요한 근거만 짧게 쓰세요")
    ops=[]
    if addition:
        plan_language(addition)
        ops.append({"op":"add","anchor":"$END","text":(" " if old.rstrip().endswith((".","!","?")) else ". ")+addition})
    if raw["remove"]!="keep":
        opts=removable_spans(old)
        if raw["remove"] not in opts:raise ValueError("format: 제공된 삭제 번호를 고르세요")
        ops.append(opts[raw["remove"]])
    validate_change(old,ops)
    return ops


def json_kind(value):
    return {type(None):"null",bool:"boolean",int:"integer",float:"number",str:"string",list:"array",dict:"object"}[type(value)]


def observed_prefix(row, target_index):
    """결정 턴보다 앞선 실제 결과만 읽고 자료형을 유지한다. 문자열 '[]'은 배열이 아니다."""
    facts=[]; previous_calls=[]
    field_types=("cn","stock_code","applicate_number","url_md5","business_number","biz_no",
                 "title","keyword","keywords","found","total","count","industry","sector","technical_field","problem","solution")
    for i,m in enumerate(row["messages"][:target_index]):
        if m["role"]!="tool":continue
        for result in json.loads(m["content"]).get("results",[]):
            previous_calls.append({"tool":result["tool"],"arguments":result.get("arguments",{})})
            output=result["output"];cid=result["call_id"]
            def add(path,value):
                fact={"message":i,"call_id":cid,"pointer":path,"type":json_kind(value)}
                if isinstance(value,(list,dict)):fact["size"]=len(value)
                elif isinstance(value,str) and len(value)>140:fact["value_sha256"]=data_digest(value)
                else:fact["value"]=value
                facts.append(fact)
            if not isinstance(output,dict):
                add("",output);continue
            for k,v in output.items():
                if k in field_types or k in ("rows","row","metadata","detail"):add("/"+k,v)
            groups=[(k,output.get(k)) for k in ("row","metadata","detail")]
            if isinstance(output.get("rows"),list):groups.extend((f"rows/{j}",v) for j,v in enumerate(output["rows"][:3]))
            for path,record in groups:
                if isinstance(record,dict):
                    for k,v in record.items():
                        if k in field_types:add("/"+path+"/"+k,v)
    return facts,previous_calls


def target_state(row,case):
    turn=case["target"]["turn"];index,note=steps(row)[turn-1];rid=case["target"]["requirement"]
    pos=note["update"]["execute"].index(rid);gold=note["tool_calls"][pos]
    prior=row["messages"][:index]
    observed,calls=observed_prefix(row,index)
    actual={}
    for i,m in enumerate(prior):
        if m["role"]=="tool":
            for result in json.loads(m["content"]).get("results",[]):
                k=(i,result["call_id"])
                if k in actual:raise ValueError("Duplicate observed call at a decision")
                actual[k]=result["output"]
    for f in observed:
        root=actual[f["message"],f["call_id"]]
        value=pointer(root,f["pointer"]) if f["pointer"] else root
        if (json_kind(value)!=f["type"] or ("size" in f and len(value)!=f["size"])
                or ("value" in f and value!=f["value"]) or ("value_sha256" in f and data_digest(value)!=f["value_sha256"])):
            raise ValueError("Typed source does not resolve in the actual pre-decision history")
    return index,gold,{"observation_cutoff_exclusive":index,"facts":observed,"earlier_calls":calls,
                        "prefix_sha256":data_digest(prior)}


def alternatives(gold,case,state):
    """반례는 학습 원본의 공개 상태로 구성한다. 평가 문항·미래 반환·정답 표시는 작성자에게 보내지 않는다."""
    topic=case["topic"];foil={"stop":True}
    id_keys=("cn","applicate_number","url_md5","business_number","biz_no","stock_code")
    if topic in ("identifier","dependency"):
        key=next((k for k in id_keys if k in gold["arguments"]),None)
        if key:
            others=[x.get("value") for x in state["facts"] if x["pointer"].endswith("/"+key)
                    and x.get("value") not in (None,"",gold["arguments"][key])]
            foil=copy.deepcopy(gold)
            if others:foil["arguments"][key]=others[0]
            else:foil["arguments"].pop(key)
    if topic=="arguments":
        foil=copy.deepcopy(gold)
        key=next((k for k in ("term","year_from","date_from","limit","min_citations","date_to_exclusive") if k in gold["arguments"]),None)
        if key:
            value=foil["arguments"][key]
            foil["arguments"][key]=(value+1 if type(value) is int else "" if value else "별도 기간")
        else:foil={"stop":True}
    if topic=="repeat":
        for previous in reversed(state["earlier_calls"]):
            alt={"name":previous["tool"],"arguments":previous["arguments"]}
            if alt!=gold:
                foil=alt;break
    if foil==gold:raise ValueError("Identical diagnostic options")
    return gold,foil


def probe(row,case,ops):
    from review_methods import PROBE_PAIRS
    early=apply(row,case,ops)
    ix,gold,public=target_state(early,case)
    _,_,_,cue=goal_of(early,case)
    initial=plan_prefix(early,case)
    tasks=initial["sources"]
    lessons={"task":case["target"]["requirement"],"goal":cue,"public_question":initial["question"],
             "plan":{k:v["text"] for k,v in tasks.items() if v["kind"]=="planned_requirement"}}
    choices={};expected={}
    def add(key,state,good,bad):
        flip=int(data_digest([row["id"],key,cue])[:4],16)%2
        choices[key]={"state":state,"options":dict(zip(("a","b"),(bad,good) if flip else (good,bad)))}
        expected[key]="b" if flip else "a"
    good,bad=alternatives(gold,case,public)
    add("actual",public,good,bad)
    for n,(state,right,wrong) in enumerate(PROBE_PAIRS[case["topic"]]):add("boundary"+str(n+1),state,right,wrong)
    return {"lesson":lessons,"checks":choices},expected,ix
