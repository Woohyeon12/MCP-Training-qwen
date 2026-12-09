"""Run ten bounded feedback rounds back-to-back. A completed round is the next round's input."""
import argparse
import fcntl
import os
import sys
import traceback
from pathlib import Path

from common import ROOT, RUN, atomic_text, digest, read, utc, write
from feedback100 import PINNED_DRIVER
from machine import verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from sequential_data import INITIAL_SHA, LOWER, ORIGINAL, initial_parent, prepare_feedback
from shared import freeze


def report_only():
    """기존 실행의 원본 완료 기록을 보존하고 저장된 1,500문항 점수만 비교한다."""
    if RUN!=ROOT/"runs/feedback-sequential-01":
        raise ValueError("Set KTL_THREE_SHOT_RUN=sequential")
    history=read(RUN/"history.json")
    if history["rounds_complete"]!=10 or history["rounds_planned"]!=10:
        raise ValueError("Wait for all ten decisions before publishing the result")
    from sequential_trials import final_comparison
    result=final_comparison(read(RUN/"experiment.json")["parent"],history["retained_alpha"])
    return freeze(RUN/"comparison-1500.json",result)


def run():
    if RUN!=ROOT/"runs/feedback-sequential-01":
        raise ValueError("Use the sequential campaign container")
    verify_docker_gpu()
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        if (RUN/"complete.json").exists():
            return
        prov=RUN/"provenance"
        prov.mkdir(exist_ok=True)
        for name in ("ktl_train.py","policy1500"):
            link_frozen(prov/name,BASE/"provenance"/name)
        if digest(prov/"ktl_train.py")!=PINNED_DRIVER:
            raise ValueError("Training driver changed")
        start=initial_parent()
        old=read(LOWER/"comparison.json")
        historical=old["models"]
        if historical["alpha"]["sha256"]!=INITIAL_SHA or [historical[k]["correct"] for k in ("alpha","feedback_1e5","feedback")]!=[1398,1383,1392]:
            raise ValueError("Historical controls do not match the registered experiment")
        freeze(RUN/"experiment.json",{"rounds":10,"new_arms_per_round":3,"calendar_waits":False,
               "parent":start,"selection_cases":1500,"external_cases":0,"physical_gpu":2,
               "prior_evaluations":{"1e-5":digest(ORIGINAL/"comparison.json"),"2e-6":digest(LOWER/"comparison.json")},
               "promotion":{"net_min":15,"practical_delta_min":0,"early_delta_max":0,"post_complete_delta_max":0,
                            "long_omitted_delta_max":-1,"requires_separate_replication":True}})
        parent=start
        peer=None
        for cycle in range(1,11):
            area=RUN/f"round-{cycle:02d}"
            area.mkdir(exist_ok=True)
            if not (area/"decision.json").is_file():
                write(RUN/"control.json",{"updated":utc(),"cycle":cycle,"of":10,"stage":"review_and_build",
                                         "parent":parent["adapter_sha256"]})
                folder=prepare_feedback(area,parent,peer,cycle)
                from sequential_trials import run_round
                run_round(area,parent,folder,cycle)
            decision=read(area/"decision.json")
            if decision["parent"]!=parent or decision["cycle"]!=cycle:
                raise ValueError("Broken round lineage")
            parent,peer=decision["retained"],decision["review_peer"]
            from sequential_trials import update_register,cleanup_round
            update_register(cycle)
            cleanup_round(area,parent)
        write(RUN/"control.json",{"updated":utc(),"cycle":10,"of":10,"stage":"summarizing_1500","parent":parent["adapter_sha256"]})
        final=report_only()
        freeze(RUN/"complete.json",final)
        write(RUN/"control.json",{"updated":utc(),"stage":"completed","cycle":10,"of":10,"result":"comparison-1500.json"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--report-only",action="store_true",help="Summarize the existing 1,500-case ledgers without GPU inference")
    if parser.parse_args().report_only:
        report_only()
        print(RUN/"comparison-1500.json")
        sys.exit(0)
    try:
        run()
    except Exception as err:
        write(RUN/"last-error.json",{"utc":utc(),"type":type(err).__name__,"message":str(err),"traceback":traceback.format_exc()})
        raise
