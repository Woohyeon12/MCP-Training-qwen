"""Build a train-only cohort from the incumbent's latest signed failures."""
import gzip
import json
from collections import Counter
from pathlib import Path

import benchmark1500 as bench
from common import ROOT, RUN, data_digest, digest, read
from curriculum import archive
from omission_data import KINDS, build, review_and_compile, select, source_pool
from omission_review import LEGACY, attach_public_evidence, first_actionable, review_episode
from qa_panel import stream
from shared import freeze

ORIGINAL=ROOT/"runs/omission-feedback-100"
LOWER=ROOT/"runs/omission-feedback-lr2e-6"
INITIAL_SHA="87ef936e7a37a012775d7be5e1ded98f1c08827e49848530cef642cb74e0ccfd"


def initial_parent():
    parent=read(LEGACY/"authoring/alpha-source.json")
    if parent["adapter_sha256"]!=INITIAL_SHA:
        raise ValueError("The recorded starting alpha changed")
    return {k:parent[k] for k in ("trial","adapter","adapter_sha256")}


FAMILIES=("feedback_lr","normal_mix","decision_pair")
PLANNER="""이전 시도 기록과 이번 알파의 근거가 있는 오답 집계를 읽는다. 선택지에서 다음에 검증할 방법 하나를 고른다.
같은 부모에서 같은 실험을 반복하지 않는다. 회복한 정답과 새 오답, 긴 요청 누락, 조기 종료를 함께 본다.
이미 실패한 방법을 개선해 다시 시험할 때는 무엇이 달라지는지 명시한다. 최종 확인용 문항은 볼 수 없다.
focus는 학습 원본의 목표나 종료 증거에 적용할 일반화된 점검 지시 한 문장이다. 고유 사례나 새 도구를 만들지 않는다."""


def previous_cycles(cycle):
    return [read(RUN/f"round-{i:02d}/decision.json") for i in range(1,cycle)]


def choose_method(area, cycle, parent, rules):
    from curriculum import STR,obj
    from omission_data import cached_oss,text_check
    previous=previous_cycles(cycle)
    if cycle<=3:
        allowed=[FAMILIES[cycle-1]]
    elif cycle<10:
        start=3 if cycle<=6 else 6
        used={d["family"] for d in previous[start:]}
        allowed=[f for f in FAMILIES if f not in used]
    else:
        strengths={f:max(((t["net"],-t["delta_long"]) for d in previous if d["family"]==f
                           for t in d["attempts"] if "net" in t),default=(-1500,-168)) for f in FAMILIES}
        allowed=[f for f in FAMILIES if strengths[f]==max(strengths.values())]
    attempts=[{"cycle":d["cycle"],"parent":d["parent"]["adapter_sha256"],"family":d["family"],
               "focus":d["focus"],"choice":d["option"],"attempts":d["attempts"]} for d in previous]
    material={"cycle":cycle,"starting_adapter":parent["adapter_sha256"],"previous_attempts":attempts,
              "historical_controls":{"original":1398,"A_1e-5":1383,"A_2e-6":1392,"denominator":1500},
              "current_observations":rules["summary"],"allowed_families":allowed,
              "options":{"feedback_lr":[[1e-5,2e-6],[2e-6,1e-6],[4e-6,2e-6]],
                         "normal_mix":[[100,75,50],[90,65,50],[100,85,65]],
                         "decision_pair":[0.1,0.05,0.2]}}
    # Store the exact proposal input; reviews of evaluation items passed here are aggregates.
    freeze(area/"proposal-input.json",material)
    if (area/"method.json").exists():
        return read(area/"method.json")
    options=[(f,i) for f in allowed for i in range(3)]
    if cycle<=3:
        options=[(allowed[0],0)]
    if 3<cycle<10:
        tried={(d["family"],d["option"]) for d in previous if d["parent"]["adapter_sha256"]==parent["adapter_sha256"]}
        options=[o for o in options if o not in tried] or options
    if cycle==10:
        ranked=sorted((d for d in previous if d["family"] in allowed and any("net" in t for t in d["attempts"])),
                      key=lambda d:max((t["net"],-t["delta_long"]) for t in d["attempts"] if "net" in t),reverse=True)
        if ranked:
            options=[(ranked[0]["family"],ranked[0]["option"])]
    names=[f+":"+str(i) for f,i in options]
    material={**material,"permitted_choices":names}
    def check(v):
        if v["choice"] not in names:raise ValueError("Unregistered or already tried proposal")
        text_check(v["focus"]);text_check(v["reason"])
    schema=obj({"choice":{"type":"string","enum":names},"focus":STR,"reason":STR})
    answer,receipt=cached_oss("plan_sequential_feedback_v1",PLANNER,material,schema,check)
    family,option=answer["choice"].split(":")
    return freeze(area/"method.json",{"family":family,"option":int(option),"focus":answer["focus"],
        "reason":answer["reason"],"source_sha256":data_digest(material),"receipt":receipt,"cycle":cycle})


def predictions(trial):
    from score_replay import inputs
    from policy_decisions import regrade
    panel,prompts,parser,grade=inputs()
    path=Path(trial)/"policy1500"
    meta=read(path/"summary.json")
    if (digest(path/"episodes.jsonl.gz")!=meta["predictions_sha256"] or
            read(path/"binding.json")["adapter_sha256"]!=meta["adapter_sha256"] or meta["summary"]["cases_sha256"]!=bench.CASE_SHA):
        raise ValueError("Unbound episode archive")
    with gzip.open(path/"episodes.jsonl.gz","rt",encoding="utf8") as src:
        out={}
        for case,record in zip(panel,map(json.loads,src),strict=True):
            if case["id"]!=record["id"] or record["decisions"][0]["prompt_sha256"]!=prompts[case["id"]]:
                raise ValueError("Evaluation prompt or ID changed")
            out[case["id"]]=regrade(case,record,parser,grade)[0]
    if len(out)!=1500:
        raise ValueError("Incomplete development panel")
    return out


def reviewed_rules(engine, area, parent, peer):
    """The incumbent's errors and the challenger's regressions remain separate sources."""
    review=area/"review"
    review.mkdir(parents=True,exist_ok=True)
    rules=review/"rules.json"
    binding={"parent":parent["adapter_sha256"],"peer":peer["adapter_sha256"] if peer else None}
    freeze(review/"binding.json",binding)
    if rules.exists():
        saved=read(rules)
        if saved["source"]!=digest(review/"oss.jsonl.gz"):
            raise ValueError("Review rules lost their receipt")
        return saved
    cached={}
    packets=[]
    if parent["adapter_sha256"]==INITIAL_SHA:
        source=ORIGINAL/"review"
        if digest(source/"oss.jsonl.gz")!=read(source/"rules.json")["source"] or digest(source/"observed-turns.jsonl.gz")!=read(source/"observed-turns-receipt.json")["sha256"]:
            raise ValueError("Historical alpha review is not bound to its observations")
        packets=[p for p in stream(source/"observed-turns.jsonl.gz") if p["source"]=="alpha"]
        cached={(p["source"],p["id"]):p for p in stream(source/"oss.jsonl.gz") if p["source"]=="alpha"}
    if peer or not packets:
        panel=bench.cases()
        models={"alpha":predictions(parent["trial"])}
        if peer:
            models["challenger"]=predictions(peer["trial"])
        fresh=[]
        engine.backend.SPLIT="test"
        engine.backend.data.cache_clear()
        for case in panel:
            uid=case["id"]
            for name,model in models.items():
                row=model[uid]
                if (row["policy_success"] or not row["missing_gold_ids"] or
                    (name=="alpha" and packets) or (name=="challenger" and not models["alpha"][uid]["policy_success"])):
                    continue
                other=models.get("challenger" if name=="alpha" else "alpha",{}).get(uid)
                pkt=review_episode(case,row,other,lambda *args:first_actionable(engine,*args),"unresolved")
                pkt["source"]=name
                fresh.append(pkt)
        packets.extend(attach_public_evidence(engine,fresh,panel,models))
        del models
    if not packets:
        raise ValueError("No confirmed omissions in the current parent's development episodes")
    archive(review/"observed-turns.jsonl.gz",packets)
    return review_and_compile(packets,directory=review,existing_reviews=cached)


def select_cohort(area, rules, cycle, parent):
    usable,_=source_pool()
    old=stream(ORIGINAL/"data/accepted.jsonl.gz")
    allocation=Counter(e["kind"] for e in old if e["target"]["n"]>=7)
    if sum(allocation.values())!=56:
        raise ValueError("Long-case quota changed")
    previous=Counter(e["id"] for e in old)
    for path in sorted(RUN.glob("round-*/cohort/data/selection.json")):
        if path.parent.parent.parent!=area:
            previous.update(r["id"] for r in read(path)["selected"])
    seed=4200+cycle
    # Prefer unused original training rows. A later cycle can revisit least-used rows
    # under new reviewed instructions when the original pool no longer supplies a stratum.
    for maximum in range(max(previous.values(),default=0)+1):
        pool={u:r for u,r in usable.items() if previous[u]<=maximum}
        try:
            picks=select(pool,rules,seed=seed,long_counts=allocation)
        except ValueError:
            continue
        if Counter(x["kind"] for x in picks if x["target"]["n"]>=7)!=allocation:
            continue
        freeze(area/"cohort/source-usage.json",{"counts_prior":dict(Counter(previous[p["id"]] for p in picks)),
            "parent":parent["adapter_sha256"],"unique":len(set(p["id"] for p in picks)),
            "disjoint_from_first_A":not bool({p["id"] for p in picks}&{p["id"] for p in old})})
        return picks
    raise ValueError("Original training pool cannot satisfy the verified 50/50 and 56-long quotas")


def prepare_feedback(area, parent, peer, cycle):
    import tempfile
    from machine import teacher
    from omission_review import PROTOCOL
    from feedback100 import validate_bundle
    from train_replay import load_engine
    cohort=area/"cohort"
    folder=cohort/"feedback100"
    if folder.exists():
        validate_bundle(folder,cohort/"data/accepted.jsonl.gz",expected_protocol=PROTOCOL)
        return folder
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        engine=load_engine(Path(tmp),save_episode_files=False)
        with teacher(area/"review",max_model_len=65536):
            rules=reviewed_rules(engine,area,parent,peer)
            method=choose_method(area,cycle,parent,rules)
            from omission_data import COMPILER,EXAMPLES,cached_oss,text_check
            from curriculum import STR,obj
            edited={}
            for kind in KINDS:
                material={"kind":kind,"prior_instruction":rules["rules"][kind]["instruction"],"review":rules["summary"][kind],
                          "generalized_focus":method["focus"],"reason_for_next_attempt":method["reason"]}
                revision,receipt=cached_oss("sequential_feedback_instruction_v1",COMPILER,material,
                                            obj({"instruction":STR}),lambda v:text_check(v.get("instruction")),EXAMPLES)
                edited[kind]={**revision,"receipt":receipt}
            effective=freeze(area/"review/generation-rules.json",{**rules,"rules":edited,"method_sha256":data_digest(method)})
            selection=select_cohort(area,effective,cycle,parent)
            build(engine,effective,workdir=cohort,selection=selection,seed=4200+cycle)
    return folder
