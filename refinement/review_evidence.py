"""검증된 오답의 선택된 턴에서 다른 판단 한 가지를 추출한다. 평가 행과 값은 내보내지 않는다."""
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

from benchmark1500 import cases
from common import round_dir, trial_dir
from decision_review import PROTOCOL as REVIEW, STATE_PROTOCOL, revision, timeline
from paired import verified_rows
from qa_panel import stream
from shared import RUN, data_digest, digest, logdir, read

IDS = ("cn", "url_md5", "applicate_number", "stock_code", "business_number", "biz_no")
ARGUMENTS = {"term", "query", "keyword", "limit", "min_citations", "date_from",
             "date_to_exclusive", "year_from", "year_to", "ipc_prefix", "sort", "sort_by", "order_by"}

# 이 문자열은 관측 사건의 뜻이다. 학습 문구와 적용 예외는 OSS가 독립 학습 문항에 맞게 작성한다.
RELATIONS = {
    "foreign_field": "상세 인수에 넣은 값이 앞선 결과의 다른 식별자 필드에서 발견됐고 실행기가 거부했다.",
    "unobserved": "실행기가 지정 필드의 미관측 식별자를 거부했다. 잘못된 값의 출처는 확정하지 않았다.",
    "argument": "같은 근거 상태에서 같은 조회의 인수 하나만 다른 두 호출 중 비교 실행이 요구를 충족했다.",
    "unfinished": "실패 실행은 종료했고 같은 상태의 비교 실행은 준비된 요구를 충족했다.",
    "independent": "빈 반환 후 실패 실행은 종료했고 같은 상태에서 독립적으로 가능한 요구가 충족됐다.",
    "dependency": "실패 행동이 새 요구를 충족하지 못했고 비교 실행은 선행 조건이 충족된 의존 요구를 처리했다.",
    "repeated": "실행기가 반복 호출을 검출했고 같은 상태의 비교 실행은 종료하거나 다른 요구를 충족했다.",
}

# 필드·도구 이름은 호출을 검산할 때만 쓴다. 생성 프롬프트에는 아래 행동 차이와 요청 구조만 전달한다.
MECHANISMS = {
    "identifier":"후속 입력을 요청 대상에 대응하는 선행 근거에서 확인하지 못했다.",
    "arguments":"요청에 명시된 조건 하나가 실제 행동의 범위에 반영되지 않았다.",
    "premature":"아직 충족할 수 있는 요구가 있는 상태에서 전체 작업을 종료했다.",
    "empty_branch":"빈 결과와 무관하게 진행할 수 있는 독립 요구를 남긴 채 종료했다.",
    "dependency":"필요한 선행 근거가 준비된 후속 요구를 처리하지 못했다.",
    "repeat":"이미 처리한 동일 조건의 작업을 반복했다.",
}
SHAPES = {"no_call":"추가 호출 없는 요청","short_serial":"짧은 직렬·단일 요청","deep_serial":"깊은 직렬 요청",
          "shallow_parallel":"얕은 병렬 요청","deep_parallel":"깊은 경로와 병렬 분기가 있는 요청"}


def shape_group(shape):
    if shape["calls"]==0:
        return "no_call"
    if shape["width"] >= 2:
        return "deep_parallel" if shape["depth"] >= 3 else "shallow_parallel"
    return "deep_serial" if shape["depth"] >= 3 else "short_serial"


def source_fields(value, rows):
    """빈 값이나 여러 필드에 동시에 나타난 값으로 출처를 단정하지 않는다."""
    if not isinstance(value, str) or not value.strip():
        return set()
    return {key for record in rows if isinstance(record, dict) for key in IDS if record.get(key) == value}


def action_summary(action):
    if action["action"] == "stop":
        return "종료"
    return "새 요구 충족" if action["new_requirements_covered"] else "새 요구 미충족"


def decision_load(case, failed_run, event):
    """문항 전체의 복잡성과 실제 오답 시점에 준비된 판단의 부담을 구별한다."""
    point = next(t for t in timeline(case,failed_run) if t["turn"] == event["turn"])
    ready = point["ready"]
    if len(ready) != event["ready"]:
        raise ValueError("Replay changed the number of available requirements at the reviewed decision")
    dependencies = [g.get("dependencies",g.get("depends_on",[])) for g in case["gold_calls"] if g["id"] in ready]
    return len(ready), sum(bool(parents) for parents in dependencies), sum(len(parents)>1 for parents in dependencies)


def general_review_questions(cycle, topic):
    """선택된 턴의 관측과 구분해, 출처·심사 기록이 있는 이전 OSS 점검 문장만 가져온다."""
    from reviewed_cot import eligible_review_question, prior_wording
    from review_methods import grounded_text
    questions = {}
    for n in range(cycle, 0, -1):
        log = revision(n)
        source = log / "reviews.jsonl.gz"
        if not source.exists():
            continue
        for entry in prior_wording(log, topic, digest(source)):
            for role, key in (("점검", "method"), ("점검", "add_when"), ("유지 경계", "boundary"), ("유지 경계", "preserve")):
                sentence = entry.get(key)
                if role in questions or not eligible_review_question(sentence):
                    continue
                try:
                    text = grounded_text(sentence)
                except ValueError:
                    continue
                if re.search(r"특허|논문|종목|재무|뉴스|기업명|거래처|광종|장비명|작업실|실제\s*식별자|계획에\s*명시된\s*식별자", text):
                    continue
                questions[role] = {"role": role, "text": text, "source_cycle": n, "source_sha256": entry["file_sha256"]}
    return list(questions.values())


def current_witness(event,row,case,peers):
    failed=next(t for t in timeline(case,row) if t["turn"]==event["turn"])
    if event.get("state_protocol")==STATE_PROTOCOL:
        if event.get("state_sha256")!=data_digest(failed["state"]):
            raise ValueError("Reviewed public state differs from the saved transcript")
        return event
    matched=[t for peer in peers for t in timeline(case,peer) if t["state"]==failed["state"]]
    if not matched:return None
    refs=[{"action":"stop" if t["stop"] else "call_or_parse","new_requirements_covered":len(t["newly"])} for t in matched]
    missing=set(row.get("missing_gold_ids",()))
    progress=any(t["newly"] & failed["ready"] & missing and t["action"]!=failed["action"] for t in matched)
    return {**event,"peer_progress":progress,"reference_decisions":refs}


def witness_keys(topic, event, row, case, peers, legacy_state=False):
    turn = event["turn"] - 1
    decision = next(d for d in row["decisions"] if d["round"] == turn)
    stop = decision["parsed_calls"] == []
    if not event["same_public_state"] or stop != (event["failed_decision"]["action"] == "stop"):
        raise ValueError("Selected review does not match the recorded decision")
    errors = [e for e in row["execution_errors"] if e["round"] == turn]
    refs = event["reference_decisions"]
    if topic == "identifier":
        outputs = [c["output"] for c in row["actual_calls"] if int(c["id"].split("_")[1]) < turn]
        outputs += [c.get("output", {}) for c in case.get("initial_observations", [])]
        records = [r for out in outputs if isinstance(out, dict)
                   for r in [out, out.get("row"), out.get("detail"), *(out.get("rows") or [])]]
        keys = set()
        for e in errors:
            for field in IDS:
                args = e["call"]["arguments"]
                if "unobserved_identifier:" + field not in e["error"] or field not in args:
                    continue
                origins = source_fields(args[field], records)
                other = next(iter(origins)) if len(origins) == 1 and field not in origins else ""
                keys.add(("foreign_field" if other else "unobserved", field, other))
        return keys
    if topic in ("premature", "empty_branch"):
        if stop and event["peer_progress"] and event["ready"] and (topic == "premature" or event["prior_empty"]):
            return {("unfinished" if topic == "premature" else "independent", "", "")}
    if topic == "repeat" and any("repeated_call_loop" in e["error"] for e in errors):
        if any(r["action"] == "stop" or r["new_requirements_covered"] for r in refs):
            return {("repeated", "", "")}
    if topic not in ("arguments", "dependency") or not event["peer_progress"]:
        return set()
    failed = next(t for t in timeline(case, row,legacy_state) if t["turn"] == turn + 1)
    targets = {g["id"]: g for g in case["gold_calls"]}
    keys = set()
    for peer in peers:
        for other in timeline(case,peer,legacy_state):
            if other["state"] != failed["state"]:
                continue
            for rid in (other["newly"] - failed["newly"]) & failed["ready"]:
                gold = targets[rid]
                if topic == "dependency" and gold.get("dependencies", gold.get("depends_on")):
                    keys.add(("dependency", "", ""))
                if topic == "arguments":
                    # 검산한 정답과 성공한 비교 호출 양쪽에서 인수가 동일할 때만 단일 차이를 인정한다.
                    correct = any(c.get("name") == gold["name"] and c.get("arguments") == gold["arguments"]
                                  and int(c["id"].split("_")[1]) == other["turn"] - 1 for c in peer["actual_calls"])
                    if not correct:
                        continue
                    for c in decision["parsed_calls"] or []:
                        if c.get("name") != gold["name"]:
                            continue
                        a, b = c["arguments"], gold["arguments"]
                        diff = {k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]}
                        if len(diff) == 1 and diff <= ARGUMENTS:
                            keys.add(("argument", diff.pop(), ""))
    return keys


@lru_cache(maxsize=6)
def review_bank(cycle,legacy_state=False):
    """익명 사건 셔플을 재생해 OSS가 선택한 바로 그 후보·턴을 연결하고 유형별 발생 건수만 보관한다."""
    log = revision(cycle)
    bundles = {v["id"]: v for v in stream(log / "review-input.jsonl.gz")}
    reviews = {v["id"]: v for v in stream(log / "reviews.jsonl.gz") if v["status"] == "verified"}
    panel = {c["id"]: c for c in cases()}
    from error_structure import graph, phase
    shapes = {k:graph([(g["id"],g.get("dependencies",g.get("depends_on",[]))) for g in c["gold_calls"]],
                      [o["id"] for o in c.get("initial_observations",[])]) for k,c in panel.items()}
    successes = Counter()
    prompts = read(RUN / "provenance/policy1500/initial-prompt-sha.json")
    ids = {k: data_digest([REVIEW, cycle, k]) for k in panel}
    runs = {k: [] for k, anon in ids.items() if anon in reviews}
    if len(runs) != len(reviews):
        raise ValueError("A verified review has no matching evaluation case")
    adapters = []
    for slot in read(logdir(cycle) / "parameters.json")["slots"]:
        metrics = read(trial_dir(round_dir(cycle), slot) / "metrics.json")
        adapters.append(metrics["adapter_sha256"])
        for k, row in verified_rows(metrics, panel, prompts):
            successes[k] += int(row["policy_success"])
            if k in runs:
                runs[k].append(row)
    counts, unresolved = Counter(), Counter()
    pattern_cases=defaultdict(set)
    references,phases,comparisons=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    loads,relations=defaultdict(Counter),defaultdict(Counter)
    for k, attempts in runs.items():
        anon = ids[k]
        review, bundle = reviews[anon], bundles[anon]
        bad = [v for v in attempts if not v["policy_success"]]
        peers = [v for v in attempts if v["policy_success"]]
        random.Random(data_digest([REVIEW, k, cycle])).shuffle(bad)
        index = int(review["event"].removeprefix("e")) - 1
        event = bundle["events"][index]
        if (event["event"] != review["event"] or review["turn"] != event["turn"] or
                review["primary"] not in event["labels"] or len(bad) != len(bundle["events"])):
            raise ValueError("Archived review witness changed")
        if not legacy_state:
            event=current_witness(event,bad[index],panel[k],peers)
        keys = witness_keys(review["primary"],event,bad[index],panel[k],peers,legacy_state) if event else set()
        if not keys:
            unresolved[review["primary"]] += 1
        group=shape_group(shapes[k])
        pair=(group,review["primary"])
        if keys:
            pattern_cases[pair].add(k)
            references[pair][bundle["reference"]] += 1
            phases[pair][phase(event["already_covered"],max(1,shapes[k]["calls"]))] += 1
            peer_actions = tuple(sorted({action_summary(action) for action in event["reference_decisions"]}))
            comparisons[pair][(action_summary(event["failed_decision"]), peer_actions, bool(event["prior_empty"]))] += 1
            loads[pair][decision_load(panel[k],bad[index],event)] += 1
            relations[pair].update({relation for relation,_,_ in keys})
        for relation, field, wrong_field in keys:
            counts[(group,review["primary"], relation, field, wrong_field)] += 1
    structure_totals={}
    for group in SHAPES:
        members=[k for k in panel if shape_group(shapes[k])==group]
        structure_totals[group]=dict(cases=len(members),successful_attempts=sum(successes[k] for k in members),
                                     attempts=len(members)*len(adapters),all_correct_cases=sum(successes[k]==len(adapters) for k in members))
    patterns={}
    prior = {topic:general_review_questions(cycle,topic) for topic in sorted({t for _,t in pattern_cases})}
    for (group,topic),members in sorted(pattern_cases.items()):
        group_key=f"c{cycle}.{group}.{topic}"
        signatures={tuple(sorted(g["name"] for g in panel[k]["gold_calls"])) for k in members}
        patterns[group_key]=dict(topic=topic,shape_group=group,observed_difference=MECHANISMS[topic],
            reviewed_cases=len(members),distinct_workflows=len(signatures),stage_counts=dict(phases[group,topic]),
            same_state_comparisons=[dict(failed=failed,reference=list(refs),previous_result_empty=empty,cases=n)
                for (failed,refs,empty),n in sorted(comparisons[group,topic].items())],
            decision_loads=[dict(ready=ready,with_prerequisite=dependent,with_multiple_prerequisites=joining,cases=n)
                for (ready,dependent,joining),n in sorted(loads[group,topic].items())],
            observed_relationships=[dict(observation=RELATIONS[relation],cases=n)
                for relation,n in sorted(relations[group,topic].items())],
            prior_review_checks=prior[topic],
            relation_types=sorted({rel for (g,t,rel,_,_) in counts if g==group and t==topic}),
            reference_counts=dict(references[group,topic]),stratum=structure_totals[group],
            depth_range=[min(shapes[k]["depth"] for k in members),max(shapes[k]["depth"] for k in members)],
            width_range=[min(shapes[k]["width"] for k in members),max(shapes[k]["width"] for k in members)],
            with_join=sum(bool(shapes[k]["joins"]) for k in members))
    records = {}
    for p in patterns.values():
        p["same_failure_by_structure"]={g:{"reviewed_cases":len(pattern_cases.get((g,p["topic"]),set())),
                "evaluated_cases":den["cases"]} for g,den in structure_totals.items()}
    for (group,topic,rel,field,wrong_field),count in sorted(counts.items()):
        pattern=f"c{cycle}.{group}.{topic}"
        key=f"{pattern}.{rel}.{field or '-'}.{wrong_field or '-'}"
        records[key]=dict(topic=topic,relation=rel,field=field,wrong_field=wrong_field,support=count,
                          shape_group=group,pattern_id=pattern)
    return dict(cycle=cycle,records=records,patterns=patterns,structure_totals=structure_totals,
                **({} if legacy_state else {"state_protocol":STATE_PROTOCOL}),
                unresolved=dict(unresolved),verified=len(reviews),
                reviews_sha256=digest(log / "reviews.jsonl.gz"), events_sha256=digest(log / "review-input.jsonl.gz"),
                parameter_adapters=adapters)
