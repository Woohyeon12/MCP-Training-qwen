"""Resume a feedback-only continuation and compare it with its signed parent on the fixed panel."""
import argparse
import fcntl
import gzip
import json
import os
import tempfile
import traceback
from collections import Counter
from pathlib import Path

import benchmark1500 as bench
from common import ROOT, RUN, digest, read, utc, write
from experiment import command
from feedback100 import PINNED_DRIVER, fit_prepared, validate_bundle
from machine import teacher, verify_docker_gpu
from omission_data import build, review_and_compile, status
from omission_review import BASE, LEGACY, PROTOCOL, attach_public_evidence, collect, initial_coverage, sources
from paired import excess, qualifies, table
from policy_decisions import regrade
from qa_panel import stream
from score_replay import inputs, rescore_trial
from shared import freeze
from train_replay import load_engine


def compare(anchor, trial, sha, proof, previous=None):
    design=read(RUN/"design.json")
    panel,prompts,parser,grade=inputs()
    long_ids=design["long_ids"]
    if len(long_ids)!=len(set(long_ids)) or len(long_ids)!=168:
        raise ValueError("Incomplete fixed workload stratum")
    regular=[]; coverage=[]; models={}
    experiments=[("alpha",anchor,design["parent"]),("feedback",trial,sha)]
    if previous:
        experiments.append(("feedback_1e5",previous/"round-01/trials/01",read(previous/"comparison.json")["models"]["feedback"]["sha256"]))
    for name,path,bound in experiments:
        folder=path/"policy1500"
        signed=rescore_trial(folder)
        if signed["adapter_sha256"]!=bound or signed["corrected"]["cases_sha256"]!=design["cases"]:
            raise ValueError("Weights or benchmark changed")
        if name=="alpha" and signed["predictions_sha256"]!=design["alpha_predictions"]:
            raise ValueError("Incumbent predictions changed")
        rows={}; omissions={}; nrefs=0; missing=0
        with gzip.open(folder/"episodes.jsonl.gz","rt",encoding="utf8") as src:
            for case,raw in zip(panel,map(json.loads,src),strict=True):
                uid=case["id"]
                if uid in rows or raw["id"]!=uid or raw["decisions"][0]["prompt_sha256"]!=prompts[uid]:
                    raise ValueError("Changed evaluation input")
                row=regrade(case,raw,parser,grade)[0]
                initial=set(design["initial_coverage"][uid])
                requirements={r["id"] for r in case["gold_calls"]}-initial
                if (initial!=initial_coverage(case,row) or (len(requirements)>=7)!=(uid in long_ids)
                        or not set(row["missing_gold_ids"])<=requirements):
                    raise ValueError("Mismatched initial coverage or reference set")
                g=bench.group(case);e=row["premature_finish"];x=excess(case,row)
                rows[uid]=(g,bool(row["policy_success"]),e,x)
                omissions[uid]=(g,not bool(row["missing_gold_ids"]),e,x)
                if uid in long_ids:
                    nrefs+=len(requirements);missing+=len(row["missing_gold_ids"])
        s=signed["corrected"]
        if len(rows)!=1500 or sum(r[1] for r in rows.values())!=s["correct"]:
            raise ValueError("Incomplete regrade")
        models[name]={"sha256":bound,"predictions_sha256":signed["predictions_sha256"],"n":1500,
                      "correct":s["correct"],"early":s["premature"],"by_group":s["by_group"],
                      "long_n":len(long_ids),"long_with_omissions":sum(not omissions[k][1] for k in long_ids),
                      "long_missing_requirements":missing,"long_required":nrefs,
                      "long_early":sum(rows[k][2] for k in long_ids)}
        regular.append(rows);coverage.append(omissions)
    keys=list(regular[0])
    def paired_groups(old,new):
        return {"all1500":table(regular[old],regular[new],keys),
                "practical500":table(regular[old],regular[new],[k for k in keys if regular[0][k][0]!="generated"]),
                "generated1000":table(regular[old],regular[new],[k for k in keys if regular[0][k][0]=="generated"]),
                "long_complete_coverage":table(coverage[old],coverage[new],long_ids)}
    groups=paired_groups(0,1)
    if groups["practical500"]["n"]!=500 or groups["generated1000"]["n"]!=1000:
        raise ValueError("Fixed dataset split changed")
    traces=stream(RUN/"review/observed-turns.jsonl.gz"); reviewed=stream(RUN/"review/oss.jsonl.gz")
    if [(r["source"],r["id"]) for r in traces]!=[(r["source"],r["id"]) for r in reviewed]:
        raise ValueError("Teacher reviews do not cover every confirmed episode")
    events=[e for p in traces for e in p["events"]]
    return freeze(RUN/"comparison.json",{"protocol":PROTOCOL,"cases_sha256":design["cases"],"models":models,
                  **({"paired_1e5_vs_2e6":paired_groups(2,1)} if previous else {}),
                  "paired":groups,"eligible_by_existing_promotion_rule":qualifies(groups),
                  "selection":{"hp":design["hp"],"audit":proof},"review":{
                  "episodes":len(traces),"confirmed_missing_requirements":len(events),
                  "distinct_cases":len({p["id"] for p in traces}),"source_episodes":dict(Counter(p["source"] for p in traces)),
                  "previously_unresolved":sum(p["prior_cause"]=="unresolved" for p in traces),
                  "teacher_uncertain":sum(r["review"]["cause"]=="uncertain" for r in reviewed),
                  "by_observation":dict(Counter(e["kind"] for e in events)),
                  "localized_requirements":sum(e["review_turn"] is not None for e in events)}})


def link_frozen(destination,source):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if not destination.exists():destination.symlink_to(source,target_is_directory=source.is_dir())
    if destination.resolve(strict=True)!=source.resolve(strict=True):raise ValueError("Unbound comparison input")


def run():
    original=ROOT/"runs/omission-feedback-100";lower=RUN==ROOT/"runs/omission-feedback-lr2e-6"
    if not lower and RUN!=original:
        raise ValueError("Wrong experiment directory")
    verify_docker_gpu()
    prov=RUN/"provenance";prov.mkdir(exist_ok=True)
    for name in ("ktl_train.py","policy1500"):
        dest=prov/name;source=BASE/"provenance"/name
        if not dest.exists():dest.symlink_to(source,target_is_directory=source.is_dir())
        if dest.resolve(strict=True)!=source.resolve(strict=True):raise ValueError("Unbound provenance")
    if digest(prov/"ktl_train.py")!=PINNED_DRIVER:raise ValueError("Unexpected driver")
    if lower:status("queued_after_1e5_evaluation",gpu=2,learning_rate=2e-6)
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        if lower:
            previous=read(original/"comparison.json");original_design=read(original/"design.json")
            hp_orig=original_design["hp"]
            if hp_orig!={"train_examples":100,"epochs":1,"learning_rate":1e-5}:raise ValueError("Invalid rate control")
            for rel in ("feedback100","data/accepted.jsonl.gz","review"):
                link_frozen(RUN/rel,original/rel)
            freeze(RUN/"design.json",{**original_design,"hp":{**hp_orig,"learning_rate":2e-6},
                   "rate_control":previous["models"]["feedback"]["sha256"],"rate_control_file_sha256":digest(original/"comparison.json")})
        folder=RUN/"feedback100";ledger=RUN/"data/accepted.jsonl.gz"
        if not folder.exists():
            status("tracing_first_unrecovered_decisions")
            with tempfile.TemporaryDirectory() as tmp:
                engine=load_engine(Path(tmp),save_episode_files=False)
                with (RUN/"review.lock").open("a") as ledger_lock:
                    fcntl.flock(ledger_lock,fcntl.LOCK_EX)
                    bound=sources()
                    packets=collect(engine,bound)
                    packets=attach_public_evidence(engine,packets,bound[1],bound[2])
                    del bound
                with teacher(RUN/"review",max_model_len=65536):
                    status("reviewing_first_missed_turn",completed=0,total=len(packets))
                    file=RUN/"review/rules.json"
                    rules=read(file) if file.exists() else review_and_compile(packets)
                    if rules["protocol"]!=PROTOCOL or rules["source"]!=digest(RUN/"review/oss.jsonl.gz"):
                        raise ValueError("Stored review rules changed")
                    build(engine,rules)
        proof=validate_bundle(folder,ledger,expected_protocol=PROTOCOL)
        if lower and proof!=previous["selection"]["audit"]:raise ValueError("Learning-rate arms have different data or labels")
        alpha=read(LEGACY/"authoring/alpha-source.json");anchor=Path(alpha["trial"])
        hp=read(RUN/"design.json")["hp"];trial=RUN/"round-01/trials/01";trial.mkdir(parents=True,exist_ok=True)
        status("training_feedback_only",n=proof["n"],gpu=2,parameters=hp)
        state,sha=fit_prepared(trial,hp,folder,proof,alpha,anchor,PROTOCOL)
        status("evaluating_1500",steps=state["step"],sha256=sha,gpu=2)
        scores=bench.validate(trial,sha,command)
        if lower:
            parent_contract=read(original/"round-01/trials/01/feedback-contract.json");contract=read(trial/"feedback-contract.json")
            if ({k:v for k,v in parent_contract.items() if k!="parameters"}!={k:v for k,v in contract.items() if k!="parameters"}
                    or {**parent_contract["parameters"],"learning_rate":2e-6}!=contract["parameters"]):
                raise ValueError("A training setting other than learning rate changed")
        result=compare(anchor,trial,sha,proof,original if lower else None)
        if scores["correct"]!=result["models"]["feedback"]["correct"]:raise ValueError("Regrade total disagrees")
        status("completed",models=result["models"],comparison=str(RUN/"comparison.json"))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__);args.add_argument("--run",action="store_true",required=True);args.parse_args()
    try:run()
    except Exception as exc:
        write(RUN/"failure.json",{"utc":utc(),"message":str(exc),"traceback":traceback.format_exc()})
        raise
