"""Build review evidence from an exact-input replay. Only generalized contrasts leave the review stage."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import json
import re

from decision_review import timeline
from review_evidence import IDS, source_fields


# The names on the left describe observed transitions. Existing training opportunity families are on the right.
TOPICS = {
    "target_choice": "dependency", "scope_carry": "arguments", "argument_source": "arguments",
    "ready_stop": "premature", "empty_independent": "empty_branch", "repeated": "repeat",
    "foreign_field": "identifier", "unobserved": "identifier",
}
# A missing conditional target, malformed output and a call-limit failure are audited, but a positive
# plan-only training target cannot demonstrate a no-call decision, parser recovery or a budget policy.
DESCRIPTIONS = {
    "target_choice": "두 후보의 선행 수치가 모두 반환됐고 요청한 지표로 계산한 선택 대상과 실제 후속 대상이 달랐다.",
    "scope_carry": "선행 집계에 한정된 기간을 후속 조회에도 추가했다. 같은 입력에서 그 제한을 뺀 요청이 요구를 충족했다.",
    "argument_source": "조회 대상이나 검색 조건의 근거가 다른 값으로 바뀌었다. 같은 도구에 요청된 값을 넣은 호출이 요구를 충족했다.",
    "ready_stop": "추가 조회를 수행할 근거가 이미 확보된 시점에 전체 실행을 종료했다.",
    "empty_independent": "요청에 맞는 빈 조회가 있었다. 그 조회에 직접·간접으로 의존하지 않는 필수 요구를 남기고 종료했다.",
    "repeated": "동일 도구와 인수가 반복됐고 실행기가 거부했다.",
    "foreign_field": "다른 식별 필드에서 얻은 값을 요청 대상의 식별자로 사용해 실행기가 거부했다.",
    "unobserved": "대상 필드에서 관측되지 않은 값을 전달해 실행기가 거부했다.",
    "no_target": "모든 필수 요구가 끝난 뒤 유효한 대상이 없는 조건부 상세를 추가 호출했다. 같은 입력에서 종료가 정답이었다.",
    "extra_filter": "동일한 조회에 참조 요청에 없는 제한을 추가했다. 해당 제한을 뺀 재실행이 원래 요구를 충족했다.",
    "format": "모델의 최종 출력이 파싱되지 않았다.",
    "budget": "실행기의 호출 한도에 도달했다.",
}

# These paired situations test the direction of a proposed rule without disclosing an evaluation question.
# The reviewer sees the situations in a shuffled order and receives neither the keys nor expected answers.
PROBES = {
    "target_choice": ("양쪽 선행 집계가 모두 도착했다. 후속 조회 대상은 요청한 비교 지표의 우승 후보로 정해야 한다.",
                      "양쪽 집계 중 하나가 아직 도착하지 않아 두 후보를 비교할 수 없다.",
                      "두 집계에 요청한 산식을 적용한 뒤 선택한 대상을 후속 인수로 넘긴다.", "선행 결과가 부족하므로 대상 결정을 보류한다."),
    "scope_carry": ("두 단계 중 기간 제약은 첫 단계에만 있다. 후속 조회에 앞 단계의 기간이 복사될 상황이다.",
                    "후속 조회에도 동일 기간을 적용하라는 요청이 있다.",
                    "앞 단계에만 적용되는 기간을 후속 조회 인수에서 제외한다.", "두 단계에 요청한 기간을 각각 적용한다."),
    "argument_source": ("후속 조회에 쓸 값의 출처가 지정됐다. 같은 대상의 다른 이름이나 다른 반환값도 선택 가능한 상태다.",
                        "요청에 지정된 출처의 값이 아직 반환되지 않아 올바른 인수를 채울 수 없다.",
                        "요청이 지정한 출처의 값을 그대로 대응시켜 조회한다.", "근거가 생길 때까지 그 값을 이용한 조회를 보류한다."),
    "ready_stop": ("필수 조회 하나가 빠져 있고 그 조회에 필요한 근거는 이미 준비됐다.",
                   "모든 필수 조회의 근거를 확보했고 더 수행할 독립 요구가 없다.",
                   "준비된 미완료 조회를 실행한다.", "조회 실행을 종료한다."),
    "empty_independent": ("요청 조건에 맞게 실행한 한 분기의 결과가 비었다. 이 결과에 의존하지 않는 다른 필수 조회가 준비됐다.",
                          "정상적으로 실행한 조회가 비었다. 남은 상세는 그 빈 결과에만 의존하고 다른 요구는 모두 끝났다.",
                          "빈 분기의 상세를 건너뛰고 독립 요구를 계속한다.", "정상적인 빈 반환을 인정하고 종료한다."),
    "repeated": ("동일 대상과 조건의 조회 결과가 이미 있다. 다른 조건의 미완료 요구가 남아 있다.",
                 "필요한 대상 또는 조건이 이전 조회와 다르고 그에 맞는 결과가 아직 없다.",
                 "동일 호출 결과는 재사용하고 남은 다른 요구를 처리한다.", "새 조건에 맞는 조회를 실행한다."),
    "foreign_field": ("필요한 식별자 필드는 반환되지 않았고 다른 필드의 값만 보인다.",
                      "요청 대상의 올바른 필드에서 해당 식별자를 확인했다.",
                      "다른 필드 값을 사용하지 않고 해당 상세 호출을 보류한다.", "관측한 올바른 식별자로 상세를 호출한다."),
    "unobserved": ("후속 조회에 필요한 식별자는 아직 관측되지 않았으나 추정값이 제시됐다.",
                   "후속 조회에 필요한 식별자가 해당 대상의 결과에서 실제로 관측됐다.",
                   "추정값을 보내지 않고 근거를 확보한다.", "관측된 식별자를 재사용해 조회한다."),
}

CLAUSE_PROTOCOL="grounded_requirement_and_field_v1"
PUBLIC_CONTRACT="published_mcp_tool_contract_v1"


@lru_cache(maxsize=32)
def _published_tools(system):
    # These are the schemas visible to the student before any calls, including the documented output.
    marker="[사용 가능한 MCP 도구]"
    if marker not in system:raise ValueError("Missing published MCP catalogue")
    records,_=json.JSONDecoder().raw_decode(system.rsplit(marker,1)[1].lstrip())
    found={}
    for entry in records:
        name=entry["name"]
        if name in found:raise ValueError("Duplicated public MCP tool")
        params=entry["parameters"]
        found[name]={"name":name,"description":entry["description"],
                     "inputs":list(params["properties"]),"required":params.get("required",[])}
    return found


def public_contracts(row, plan):
    systems=[m["content"] for m in row["messages"][:plan["first_plan_message"]]
             if m["role"]=="system" and "[사용 가능한 MCP 도구]" in m["content"]]
    if len(systems)!=1:raise ValueError("Expected one public MCP catalogue before the plan")
    catalogue=_published_tools(systems[0]);sources=plan["sources"];goal=sources[plan["planned_requirement"]]
    return {"target":catalogue[goal["tool"]],"parents":{p:catalogue[sources[p]["tool"]] for p in goal["after"]
            if sources[p]["tool"] in catalogue}}


def validate_contract_wording(clause, contract):
    """Catch explicit scope/identifier substitutions also seen in drafts accepted by the model."""
    description=contract["description"]
    individual=r"(?:각(?:각의)?\s*(?:특허|논문|기사)(?:\s*의|\s*별)?|(?:특허|논문|기사)\s*별(?:로|의)?)"
    count=r"\s*(?:표본\s*|스냅샷\s*|캡처\s*)?(?:전체\s*)?(?:일치|매칭)\s*(?:건수|수|개수)"
    row_count=re.search(individual+count,clause)
    if (row_count and any(k in description for k in ("matched_selected_count","matched_snapshot_count","matched_captured_count"))
            and not re.match(r"(?:이|가|은|는)?\s*(?:아니|아닌|아님|대신)",clause[row_count.end():])):
        raise ValueError("일치 건수는 목록 조회의 결과입니다. 각 문서의 속성으로 바꾸지 마세요")
    if contract["required"]==["url_md5"]:
        explicit_key=re.search(r"url_md5|md5|해시|해쉬|해싱",clause,re.I)
        raw_as_key=re.search(r"(?:원문\s*주소|원본\s*주소|(?<![A-Za-z0-9_])URL(?![A-Za-z0-9_])|링크)(?:\s*(?:문자열|필드|주소|값))?(?:을|를|으로|로)\s*(?:직접\s*)?(?:사용|이용|전달|넣|입력|넘|조회|호출|상세\s*조회)",clause,re.I)
        reversed_binding=re.search(r"(?:url_md5|MD5\s*해시|URL\s*해시)\s*(?:대신|말고)\s*(?:원문\s*|원본\s*)?(?:URL(?![A-Za-z0-9_])|링크)",clause,re.I)
        if raw_as_key and (reversed_binding or (not explicit_key and not re.match(r"(?:하)?지(?:는)?\s*(?:않|말)",clause[raw_as_key.end():]))):
            raise ValueError("기사 상세 인수는 목록 행의 url_md5입니다. 원문 URL과 구분하세요")


FIELD_WORDS={"cn":("논문 식별","논문 번호","논문번호","논문의 식별","CN"),
             "url_md5":("기사 식별","기사의 식별","URL","url_md5","기사 번호"),
             "stock_code":("종목코드","종목 코드","기업 코드","기업코드"),
             "applicate_number":("출원번호","출원 번호","특허 식별"),
             "company_name":("기업명","회사명","법인명","기업 이름"),
             "query":("검색어","검색 키워드","질의어","검색 조건","query"),
             "term":("검색어","검색 키워드","질의어","검색 조건","term")}
TOOL_WORDS={"search_company_patents":("특허","출원 목록","표본"),
            "search_portal_news":("뉴스","기사"),"search_papers":("논문","문헌")}


def clause_focus(contrast, plan, *, original_request=False):
    """Give the writer only the goal, tool/argument names and direction observable from the original request."""
    witness=contrast["witness"];rel=witness["relation"];rid=plan["planned_requirement"];target=plan["sources"][rid]
    focus={"requirement":rid,"goal":target["text"],"target_tool":target["tool"],"parents":target["after"],
           "relation":rel,"field":witness.get("field",""),
           "scope":"편집은 이 요구가 실행할 조회와 그 인수에 연결한다. sources에 현재 목표와 질문 또는 선행 요구를 함께 선택한다. 다른 단계의 설명만 추가하면 원문을 유지한다."}
    if original_request:
        focus["scope"]=("수정할 조회는 requirement와 goal에 지정돼 있다. sources에는 원 질문이나 선행 목표 중 판단의 근거를 선택한다. "
            "원 질문의 비교·기간·출처 조건을 현재 목표의 인수에 연결하는 실제 판단 한 문장을 쓴다. 다른 단계를 편집한다고 설명하지 않는다.")
        focus["request_lines"]=[k for k,v in plan["sources"].items() if v["kind"]=="user_request"]
    if rel=="target_choice":
        focus["comparison_metric"]=contrast["basis"]["metric"]
        focus["scope"]+=" 두 후보의 요청 지표를 먼저 비교하고 선택한 대상의 코드를 후속 조회에 연결한다. 수치와 기업을 서로 비교하지 않는다."
    if rel=="scope_carry":
        focus["period_scope"]=contrast["basis"]["period_scope"]
        focus["scope"]+={"explicitly_shared":" 원 질문이 같은 기간을 명시하므로 이 후속 조회에도 같은 범위를 적용한다.",
            "child_specific":" 원 질문이 이 후속 조회에 따로 지정한 기간과 앞 단계 기간을 구분한다.",
            "parent_only":" 앞 단계에만 명시된 기간을 이 후속 조회에 복사하지 않는다."}[focus["period_scope"]]
    if rel in ("argument_source","foreign_field","unobserved"):
        focus["scope"]+=" 지정된 인수가 원 질문 또는 어느 선행 결과의 어떤 값인지, 이 조회에 어떻게 전달하는지 설명한다."
    return focus


def validate_clause(text, refs, focus):
    """Reject explicitly contradictory edits before asking the independent reader to locate their target."""
    rid=focus["requirement"]
    # The edit target is already bound by the plan pointer. Sources identify its *evidence*.
    if not any(ref!=rid for ref in refs):raise ValueError("원 질문이나 선행 요구에서 이 판단의 근거를 선택하세요")
    named=set(re.findall(r"(?<![A-Za-z0-9])r[0-9]+(?![A-Za-z0-9])",text))
    if named and not named.intersection({rid,*focus["parents"]}):
        raise ValueError("이 문장은 다른 요구만 설명합니다. 현재 목표의 조회와 판단에 연결하세요")
    rel=focus["relation"]
    if rel in ("scope_carry","argument_source","target_choice"):
        cues=TOOL_WORDS.get(focus["target_tool"],())
        if cues and not any(v in text for v in cues):
            raise ValueError("이 문장에는 수정 대상 조회가 없습니다. 원래 목표가 수행할 조회를 밝혀 주세요")
    if rel in ("argument_source","foreign_field","unobserved"):
        field=focus["field"];cues=FIELD_WORDS.get(field,())
        if cues and not any(v.casefold() in text.casefold() for v in (*cues,field)):
            raise ValueError("이번에 검증하는 인수가 문장에 없습니다. 해당 필드가 어떤 근거에서 오는지 설명하세요")
    if rel=="scope_carry":
        if not re.search("기간|연도|날짜|범위",text):raise ValueError("후속 조회에 적용되는 기간 범위를 명시하세요")
        if focus["period_scope"]=="explicitly_shared" and re.search(r"(?:유지|적용|사용)하지\s*(?:않|말)|기간.{0,12}(?:배제|제외)",text):
            raise ValueError("원 질문이 같은 기간을 명시했습니다. 후속 조회에서 그 기간을 배제하는 표현을 바로잡으세요")
    if rel=="target_choice" and re.search(r"(?:증가폭|감소폭|집계값|평균값|수치)[이가].{0,40}(?:대상|기업|식별자)(?:와|과).{0,8}일치",text):
        raise ValueError("수치와 식별자는 비교 대상이 다릅니다. 지표끼리 비교한 후 선택한 기업을 후속 인수로 연결하세요")


def target_reading(plan, clause, digest):
    """Give a blind reader distinct goals from the same question with anonymous, shuffled labels."""
    def clean(s):
        return re.sub(r"(?<![A-Za-z0-9])r[0-9]+(?![A-Za-z0-9])","",s).strip()
    rid=plan["planned_requirement"];answer=clean(plan["sources"][rid]["text"])
    choices={clean(v["text"]) for v in plan["sources"].values() if v["kind"]=="planned_requirement"}
    ordered=sorted(choices,key=lambda v:digest([CLAUSE_PROTOCOL,clean(clause),v]))
    options={"g"+str(i+1):v for i,v in enumerate(ordered)}
    return {"clause":clean(clause),"candidate_goals":options},next(k for k,v in options.items() if v==answer)


def scope_probe(lesson, instruction, digest):
    a,b,right,left=PROBES[lesson]
    # The boxes describe the world; neither includes which answer the checker expects.
    flip=int(digest([lesson,instruction,"situations"])[:4],16)%2
    cases=(b,a) if flip else (a,b)
    swap=int(digest([lesson,instruction,"actions"])[:4],16)%2
    options=(left,right) if swap else (right,left)
    expected={}
    for key,case in zip(("x","y"),cases):
        expected[key]="ab"[options.index(right if case==a else left)]
    return {"proposed_rule":instruction,"situations":dict(zip(("x","y"),cases)),
            "actions":dict(zip(("a","b"),options))},expected

def parents(node):
    return set(node.get("dependencies", node.get("depends_on", [])))


def ancestors(rid, nodes):
    todo = list(parents(nodes[rid]))
    seen = set()
    while todo:
        parent = todo.pop()
        if parent not in seen:
            seen.add(parent)
            if parent in nodes:
                todo.extend(parents(nodes[parent]))
    return seen


def compact_observation(call):
    """Show the reviewer values needed for this decision, including legitimate zeroes."""
    out = call.get("output", {})
    result = {"id": call["id"], "tool": call.get("name", call.get("tool")), "arguments": call.get("arguments", {})}
    if not isinstance(out, dict):
        return result
    for key in ("found", "total", "year_counts", "matched_count", "total_matches"):
        if key in out:
            result[key] = out[key]
    rows = out.get("rows")
    if isinstance(rows, list):
        result["returned_rows"] = len(rows)
    keys = {*IDS, "title", "company_name", "doi", "year", "citation_count", "patent_title", "invention_title"}
    records = [out, out.get("row"), out.get("detail"), *(rows[:10] if isinstance(rows, list) else [])]
    result["returned_values"] = [{k:v for k,v in rec.items() if k in keys and not isinstance(v,(dict,list))}
                                 for rec in records if isinstance(rec,dict) and keys.intersection(rec)]
    return result


def comparison(question, observations):
    """Recompute a choice only when the requested metric, direction and both observed series are unambiguous."""
    families = {"increase": ("증가폭","증가량"), "decrease": ("감소폭","감소량"), "mean": ("연평균","연 평균"),
                "total": ("기간 합계","출원 합계","기간 총합","기간합계"), "last": ("마지막 연도 출원 건수","마지막 연도 건수")}
    # An end year can also be mentioned when defining a difference. That phrase alone does not change the metric.
    matches = [k for k in ("increase","decrease","mean","total") if any(w in question for w in families[k])]
    if set(matches)=={"mean","total"} and ("나눈" in question or "나누" in question):
        matches=["mean"]
    if not matches:
        matches = ["last"] if any(w in question for w in families["last"]) else []
    lower = any(w in question for w in ("작은 쪽","낮은 쪽","적은 쪽","작은 기업","낮은 기업"))
    higher = any(w in question for w in ("큰 쪽","높은 쪽","많은 쪽","큰 기업","높은 기업","많은 기업"))
    if len(matches)!=1 or lower==higher:
        return None
    metric = matches[0]
    series = {}
    for obs in observations:
        args = obs.get("arguments", {})
        stock = args.get("stock_code")
        rows = obs.get("output", {}).get("year_counts")
        if not stock or not isinstance(rows, list) or not rows:
            continue
        if any(not isinstance(x,dict) or type(x.get("year")) is not int or type(x.get("distinct_applications")) is not int for x in rows):
            return None
        ordered = sorted((x["year"],x["distinct_applications"]) for x in rows)
        years = [y for y,_ in ordered]
        if type(args.get("year_from")) is not int or type(args.get("year_to")) is not int or years!=list(range(args["year_from"],args["year_to"]+1)):
            return None
        if stock in series and series[stock]["years"]!=ordered:
            return None
        values = [n for _,n in ordered]
        score = {"increase":values[-1]-values[0], "decrease":values[0]-values[-1], "total":sum(values),
                 "mean":Fraction(sum(values),len(values)), "last":values[-1]}[metric]
        series[stock] = {"id":obs["id"], "years":ordered, "score":score}
    if len(series)!=2 or len({tuple(y for y,_ in x["years"]) for x in series.values()})!=1:
        return None
    stocks = sorted(series, key=lambda k:series[k]["score"], reverse=higher)
    if series[stocks[0]]["score"]==series[stocks[1]]["score"]:
        return None  # Tie-break order needs a separate witness tied to the user's original record order.
    return {"metric":metric,"choice":stocks[0],"other":stocks[1],"series":{
        k:{**v,"score":str(v["score"])} for k,v in series.items()}}


def carried_period(args, expected, calls):
    dates = (args.get("date_from"),args.get("date_to_exclusive"))
    if not all(dates) or expected.get("date_from") or expected.get("date_to_exclusive"):
        return False
    for call in calls:
        a=call.get("arguments",{})
        if call.get("output",{}).get("year_counts") and type(a.get("year_from")) is int and type(a.get("year_to")) is int:
            if dates==(f"{a['year_from']:04}-01-01",f"{a['year_to']+1:04}-01-01"):
                return True
    return False


def training_period(question, call, observations):
    """Use the training request's own period. A shared window is legitimate when explicitly requested."""
    name=call["name"]; args=call["arguments"]
    if name not in ("search_papers","search_company_patents","search_portal_news"):return None
    spans={(a["arguments"].get("year_from"),a["arguments"].get("year_to"))
           for a in observations if a["output"].get("year_counts")}
    if len(spans)!=1:return None
    start,end=spans.pop()
    if not all(type(v) is int for v in (start,end)):return None
    fields=(("year_from","year_to") if name=="search_papers" else ("date_from","date_to_exclusive"))
    parent=((start,end) if name=="search_papers" else (f"{start:04}-01-01",f"{end+1:04}-01-01"))
    own=tuple(args.get(k) for k in fields)
    foil=dict(args)
    if own==parent:
        # Without an explicit transfer the identical numbers alone do not establish which step defined them.
        if name!="search_company_patents" or not re.search(r"(?:같은|해당|동일(?:한)?)\s*기간.{0,24}특허",question):return None
        for key in fields:foil.pop(key,None)
        return foil,"explicitly_shared",start,end,"사용자가 기간 제한은 앞 단계에만 두고 후속 조회는 기간 제한 없이 하라고 변경했다."
    if bool(own[0])!=bool(own[1]):return None
    foil.update(zip(fields,parent))
    return foil,"child_specific" if all(own) else "parent_only",start,end,"후속 조회에도 앞 단계와 동일한 기간만 적용하라고 사용자가 변경했다."


def prove(case, row, reference, turn):
    """Separate a terminal symptom, a wrong invocation, and an independently executable sibling."""
    decisions=row["decisions"]; n=turn-1; d=decisions[n]
    if not reference or reference["decisions"][n]["prompt_sha256"]!=d["prompt_sha256"]:
        raise ValueError("No successful continuation from the exact reviewed input")
    pt=timeline(case,row)[n]; alt=timeline(case,reference)[n]
    if pt["state"]!=alt["state"]:raise ValueError("Exact continuation changed the observed state")
    gold={g["id"]:g for g in case["gold_calls"]}
    before=[a for a in row["actual_calls"] if int(a["id"].split("_")[1])<n]
    previous=[a for a in before if int(a["id"].split("_")[1])==n-1]
    empty=[a for a in previous if a["output"].get("rows")==[] or a["output"].get("found") is False]
    ready=set(row["missing_gold_ids"]) & pt["ready"] & alt["newly"]
    eq=defaultdict(set)
    for m in row["equivalence_audit"]:eq[m["actual_id"]].add(m["gold_id"])
    empty_ids={k for a in empty for k in eq[a["id"]]}
    independent=sorted(g for g in ready if empty_ids and all(eq[a["id"]] for a in empty) and not ancestors(g,gold)&empty_ids)
    refs=[a for a in reference["actual_calls"] if int(a["id"].split("_")[1])==n]
    err=[e for e in row["execution_errors"] if e["round"]==n]
    stop=d["parsed_calls"]==[]; proof={}
    if stop and ready:
        proof["ready_stop"]={"ready":sorted(ready)}
        if independent:proof["empty_independent"]={"empty":sorted(empty_ids),"independent":independent}
    lookups=(empty if stop else d["parsed_calls"]) or []
    history=[*case.get("initial_observations",[]),*before]
    for rid in sorted(ready):
        g=gold[rid];args=g["arguments"]
        for a in lookups:
            if a["name"]!=g["name"]:continue
            used=a["arguments"]
            if carried_period(used,args,history):
                proof["scope_carry"]={"used":used,"expected":args,"target":rid}
            if used.get("stock_code") and used["stock_code"]!=args.get("stock_code"):
                calc=comparison(case["question"],history)
                if calc and calc["choice"]==args.get("stock_code") and calc["other"]==used["stock_code"]:
                    proof["target_choice"]={**calc,"used":used["stock_code"],"target":rid}
            fields=[k for k in ("query","term","company_name","stock_code","cn","url_md5","applicate_number")
                    if args.get(k) and used.get(k)!=args[k]]
            if fields and "target_choice" not in proof:
                proof["argument_source"]={"fields":fields,"used":used,"expected":args,"target":rid}
            extra=[k for k in ("term","date_from","date_to_exclusive","ipc_prefix") if used.get(k) and not args.get(k)]
            if extra and "scope_carry" not in proof:
                proof["extra_filter"]={"fields":extra,"used":used,"expected":args,"target":rid}
    records=[rec for a in history for rec in compact_observation(a).get("returned_values",[])]
    for e in err:
        if "repeated_call_loop" in e["error"] and (alt["stop"] or alt["newly"]):
            proof["repeated"]={"call":e["call"],"error":e["error"]}
        for fld in IDS:
            args=e["call"]["arguments"]
            if f"unobserved_identifier:{fld}" not in e["error"] or fld not in args:continue
            if not row["missing_gold_ids"] and alt["stop"]:
                proof["no_target"]={"field":fld,"used":args[fld],"required_remaining":0}
            else:
                origins=source_fields(args[fld],records)
                rel="foreign_field" if len(origins)==1 and fld not in origins else "unobserved"
                proof[rel]={"field":fld,"used":args[fld],"previous_fields":sorted(origins)}
    if "output_parse_failure" in row["flags"] and d["parsed_calls"] is None:proof["format"]={"flag":"output_parse_failure"}
    if "call_budget" in row["flags"] and not proof:proof["budget"]={"flag":"call_budget"}
    return proof,{"exact_input_sha256":d["prompt_sha256"],"actual":d["parsed_calls"],"correct_calls":reference["decisions"][n]["parsed_calls"],
                  "correct_returns":[compact_observation(a) for a in refs],"observed_empty_calls":[compact_observation(a) for a in empty],
                  "already_ready":sorted(pt["ready"]),"remaining_at_end":row["missing_gold_ids"],"correct_episode_passed":True}
