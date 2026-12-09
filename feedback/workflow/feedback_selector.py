"""Use signed paired regressions to revise the next training-only cohort selector."""
import gzip
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

from common import data_digest, digest, read
from shared import freeze, units_db

ORIGINAL = "검증된 리뷰 유형과 함께 적용할 수 있는 독립 학습 원본을 고른다. 유형별 검수 건수의 제곱근에 비례하여 순환 선별한다."
REVISE = """다음 피드백 학습용 사례를 선별하는 기존 프롬프트를 한국어 두세 문장으로 수정한다.
정답에서 오답으로 바뀐 유형을 우선 보완하고, 오답에서 정답으로 바뀐 유형의 올바른 판단도 유지한다.
두 방향을 같은 오류로 합산하지 않는다. 근거가 없는 원인을 추정하지 않는다. 빈도와 실제 후보가 있는 범위를 고려한다.
구조와 판단 관계로만 표현한다. 개별 질문, 호출명, 식별값을 쓰지 않는다. 입력은 추적용 집계다."""
ALLOCATE = """선별 프롬프트를 실제 학습 원본의 표집 비중으로 변환한다. 각 입력 유형에 양의 정수 상대 비중을 준다.
가용 학습 원본 수와 리뷰 지지를 고려한다. 표집은 중복과 평가 문항을 제외한 원본에서만 실행된다."""


def signed_changes(prior):
    """Read the two full transcripts with the same corrected parser, including previously correct cases."""
    from paired import excess
    from policy_decisions import regrade
    from score_replay import inputs
    parent,candidate=prior["parent"],prior["feedback_source"]
    tr=Path(candidate["trial"]);comp=read(tr/"comparison.json")
    if (comp["original_adapter"]!=parent["sha"] or comp["new_adapter"]!=candidate["sha"]
            or read(tr/"feedback-effect.json")["comparison"]!=digest(tr/"comparison.json")):
        raise ValueError("Unbound source of regression feedback")
    panel,prompts,parser,grade=inputs();archives=[];models=[]
    for ref,key in [(parent,"baseline_predictions"),(candidate,"new_predictions")]:
        folder=Path(ref["trial"])/"policy1500";p=folder/"episodes.jsonl.gz";binding=read(folder/"binding.json")
        if (digest(p)!=comp[key] or read(folder/"summary.json")["predictions_sha256"]!=comp[key]
                or binding["adapter_sha256"]!=ref["sha"]):
            raise ValueError("The compared model or prediction archive changed")
        archives.append(p);models.append(binding["model"])
    changed={"regressed":[],"recovered":[]};seen=set()
    with gzip.open(archives[0],"rt",encoding="utf8") as left,gzip.open(archives[1],"rt",encoding="utf8") as right:
        for case,a,b in zip(panel,map(json.loads,left),map(json.loads,right),strict=True):
            uid=case["id"]
            if uid in seen or any(r["id"]!=uid or r["model"]!=model or
                    r["decisions"][0]["prompt_sha256"]!=prompts[uid] for r,model in zip((a,b),models)):
                raise ValueError("Unmatched evaluation episode")
            seen.add(uid)
            a,b=(regrade(case,row,parser,grade)[0] for row in (a,b))
            if a["policy_success"]==b["policy_success"]:continue
            failed,peer,direction=(b,a,"regressed") if a["policy_success"] else (a,b,"recovered")
            boundary="stopped_with_missing" if failed["premature_finish"] else (
                "called_after_completion" if excess(case,failed)>0 else "other")
            changed[direction].append({"id":uid,"record":failed,"passing_peer":peer,"boundary":boundary})
    if (len(seen)!=1500 or len(changed["regressed"])!=prior["feedback_lost"]
            or len(changed["recovered"])!=prior["feedback_gained"]):
        raise ValueError("Changed cases do not reproduce the cycle decision")
    return changed,comp


def incorporate(bank,prior,auth):
    """Keep individual test traces in the reviewer. Only mechanism counts cross into selection."""
    from alpha_review import aggregate_bank,collect,review_all
    from review_evidence import shape_group
    folder=auth/"transitions";folder.mkdir(parents=True,exist_ok=True)
    changed,comp=signed_changes(prior)
    summary={"parent":prior["parent"]["sha"],"candidate":prior["feedback_source"]["sha"],
             "comparison":digest(Path(prior["feedback_source"]["trial"])/"comparison.json"),"counts":{},
             "unresolved":{},"by_pattern":{},"boundaries":{},"review_hashes":{}}
    for direction,source,proof in [("regressed",prior["feedback_source"],"new_predictions"),
                                   ("recovered",prior["parent"],"baseline_predictions")]:
        records=changed[direction];src={"adapter_sha256":source["sha"],"predictions_sha256":comp[proof]}
        items=collect(src,records,folder/(direction+"-inputs.jsonl.gz"),direction)
        reviews=review_all(items,src,folder/(direction+"-reviews.jsonl.gz"),direction)
        current=aggregate_bank(src,records,items,reviews,folder,direction)
        summary["counts"][direction]=len(records);summary["unresolved"][direction]=sum(current["unresolved"].values())
        summary["review_hashes"][direction]=current["reviews_sha256"]
        item_by_id={i["id"]:i for i in items}
        # The review's primary diagnosis is a disjoint count. Secondary diagnoses are left in the review archive.
        boundaries={r["id"]:r["boundary"] for r in records}
        primary=Counter()
        for review in reviews:
            uid=review["id"]
            key="alpha."+shape_group(item_by_id[uid]["shape"])+"."+review["answer"]["primary"]
            primary[key]+=1
            ends=summary["boundaries"].setdefault(key,{}).setdefault(direction,{})
            boundary=boundaries[uid];ends[boundary]=ends.get(boundary,0)+1
        for key,n in primary.items():
            summary["by_pattern"].setdefault(key,{})[direction]=n
        for key,pattern in current["patterns"].items():
            if direction=="regressed" and key not in bank["patterns"]:
                bank["patterns"][key]={**pattern,"paired_regression_only":True,"prior_review_checks":[]}
    bank["selection_evidence"]=freeze(folder/"review-summary.json",summary)


def selection_weights(groups,rules,auth,previous_prompt):
    """The OSS-written instruction is the actual system input of the allocation call."""
    import review_patch as edit
    from curriculum import STR,obj
    evidence=rules["bank"]["selection_evidence"]
    rows={}
    for key,candidates in sorted(groups.items()):
        pat=rules["bank"]["patterns"][key];old=pat.get("previous_feedback",{}).get("observed",{})
        rows[key]={"available_originals":len({c["id"] for c in candidates}),"shape":pat["shape_group"],
                   "relationship":pat["observed_difference"],"applied_last_time":old.get("fitted_examples",0),
                   "last_alpha_review_support":0 if pat.get("paired_regression_only") else pat["reviewed_cases"],
                   **{d:evidence["by_pattern"].get(key,{}).get(d,0) for d in ("regressed","recovered")}}
    if not rows:raise ValueError("No training opportunity for the paired review")
    material={"previous_selection_prompt":previous_prompt,"available_training_strata":rows,
              "all_primary_outcomes":evidence["by_pattern"],"observed_stop_or_continue":evidence["boundaries"],
              "paired_totals":evidence["counts"],"unresolved":evidence["unresolved"]}
    def check_text(answer):
        from alpha_review import generic
        rule=answer.get("selection_prompt")
        if not generic(rule) or not 12<=len(rule)<=640 or rule.strip()==previous_prompt.strip():
            raise ValueError("주제, 수치, 영문 식별자 없이 선별 기준과 보존 조건을 한국어로 새로 작성하세요")
    schema=obj({"selection_prompt":STR})
    weight_schema=obj({key:{"type":"integer","minimum":1,"maximum":100} for key in rows})
    def check_weights(answer):
        if set(answer)!=set(rows) or any(type(v) is not int or not 1<=v<=100 for v in answer.values()):
            raise ValueError("제시된 각 유형에 정수 상대 비중 하나를 배정하세요")
    with closing(units_db(1)) as db:
        revision=edit.model_step(db,"revise_training_selector",REVISE,material,schema,check_text)
        instruction=revision["output"]["selection_prompt"]
        system=ALLOCATE+"\n"+instruction
        allocation=edit.model_step(db,"allocate_training_selector",system,{"training_strata":rows},weight_schema,check_weights)
    freeze(auth/"transitions/selection-prompt.json",{"previous":previous_prompt,"prompt":instruction,
           "review_summary_sha256":data_digest(evidence),"revision":revision,"revision_input":material,
           "allocation_system":system,"allocation":allocation})
    return allocation["output"]
