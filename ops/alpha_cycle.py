"""Review alpha failures, edit 100 original trajectories, fit 35B and compare the fixed 1,500 cases."""
import argparse
import fcntl
import gzip
import json
import os
import sys
import tempfile
import traceback
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"refinement"),str(ROOT/"src")]
import benchmark1500 as bench
import data
from common import CFG,RUN,CAMPAIGN,FEEDBACK_CYCLE,atomic_text,digest,params_text,read,round_dir,trial_dir,utc,write
from experiment import command,training
from machine import teacher,verify_docker_gpu
from policy_decisions import regrade
from score_replay import inputs,rescore_trial
from shared import freeze
from three_shot_data import ALPHA_ONLY,ANCHOR,AUTH,BASE,TASK,author,build,prime,status,verified_dataset
from train_replay import load_engine


def compare(trial,sha,feedback_proof=None):
    old,new=ANCHOR/"policy1500",trial/"policy1500"
    a,b=rescore_trial(old),rescore_trial(new)
    if a["adapter_sha256"]!=read(TASK/"identity.json")["reference"] or b["adapter_sha256"]!=sha:
        raise ValueError("Evaluation archive and trained weights do not match")
    panel,prompts,parser,grade=inputs()
    groups={}
    campaign=feedback_proof is not None and (CAMPAIGN/"design.json").is_file()
    if campaign:
        import feedback_cycle as loop
        labels=loop.review_labels(AUTH);lessons=defaultdict(Counter);end_counts=Counter()
    with gzip.open(old/"episodes.jsonl.gz","rt",encoding="utf8") as x,gzip.open(new/"episodes.jsonl.gz","rt",encoding="utf8") as y:
        for case,first,second in zip(panel,map(json.loads,x),map(json.loads,y),strict=True):
            if any(r["id"]!=case["id"] or r["decisions"][0]["prompt_sha256"]!=prompts[case["id"]] for r in (first,second)):
                raise ValueError("Different per-case inputs")
            v,w=(regrade(case,r,parser,grade)[0] for r in (first,second))
            if campaign:loop.observe(case,v,w,labels,lessons,end_counts)
            for key in ("all",bench.group(case)):
                m=groups.setdefault(key,Counter());m["n"]+=1
                m["gained"]+=int(w["policy_success"] and not v["policy_success"])
                m["lost"]+=int(v["policy_success"] and not w["policy_success"])
                m["early_resolved"]+=int(v["premature_finish"] and not w["premature_finish"])
                m["new_early"]+=int(w["premature_finish"] and not v["premature_finish"])
    for k,m in groups.items():
        o,n=(r["corrected"] if k=="all" else r["corrected"]["by_group"][k] for r in (a,b))
        if (m["n"]!=o["n"] or m["n"]!=n["n"] or m["gained"]-m["lost"]!=n["correct"]-o["correct"]
                or m["new_early"]-m["early_resolved"]!=n["premature"]-o["premature"]):
            raise ValueError("Per-item differences do not reproduce the reported totals")
    result={"baseline":a["corrected"],"treatment":b["corrected"],"paired":{k:dict(v) for k,v in groups.items()},
            "original_adapter":a["adapter_sha256"],"new_adapter":sha,"baseline_predictions":a["predictions_sha256"],
            "new_predictions":b["predictions_sha256"],"initial_prompts":digest(BASE/"provenance/policy1500/initial-prompt-sha.json"),
            "dataset_audit":feedback_proof if feedback_proof is not None else verified_dataset(),"original_training_gpus":read(TASK/"identity.json")["base_world_size"],
            "new_training_gpus":1,"effective_batch":8}
    if feedback_proof is not None:
        result["continuation"]=read(trial/"feedback-contract.json")
        result["diagnostics"]=read(trial/"diagnostics/summary.json")
    if (AUTH/"alpha-source.json").is_file():
        result["review_source"]=read(AUTH/"alpha-source.json")
    freeze(trial/"comparison.json" if feedback_proof is not None else TASK/"comparison.json",result)
    if campaign:loop.save_effect(trial,result,lessons,end_counts)
    return result


def prepare_edits(count=100):
    """Keep one teacher service up across review, prompt editing and writing the supervised examples."""
    if ALPHA_ONLY:
        from alpha_review import collect,ensure_source,make_bank,review_all
        src=ensure_source()
    from three_shot_data import accepted_path
    if accepted_path(count).is_file():return
    with ThreadPoolExecutor(max_workers=1) as cpu:
        if ALPHA_ONLY:
            status("launching_gpu2_oss_and_replaying_alpha",source=f"{src['round']:02}/{src['slot']:02}",target=src["wrong"])
            inputs=cpu.submit(collect)
        else:
            status("starting_oss_120b",gpu=2)
        with teacher(AUTH,max_model_len=65536):
            if ALPHA_ONLY:
                items=inputs.result()
                make_bank(items,review_all(items))
                prime()
            with tempfile.TemporaryDirectory(prefix="ktl-cot-author-") as scratch:
                author(load_engine(Path(scratch),save_episode_files=False),target=count)


def feedback_run(slot=2,hp=None):
    import feedback100 as feedback
    import feedback_eval
    from alpha_review import ensure_source
    source=ensure_source()
    hp=hp or feedback.HP;n=hp["train_examples"];folder=feedback.data_for(n)
    trial=trial_dir(round_dir(FEEDBACK_CYCLE),slot)
    if slot==2:
        freeze(TASK/"feedback-intent.json",{"protocol":feedback.PROTOCOL,"parent_sha256":source["adapter_sha256"],
            "source_pool":1000,"fit_examples":n,"evaluation_only":1500,"trial":str(trial),"parameters":hp})
    if not folder.is_dir():
        if n!=50:prepare_edits(n)
        status("building_feedback_data",target=n,slot=slot)
        with tempfile.TemporaryDirectory(prefix="ktl-feedback-build-") as scratch:
            feedback.prepare(load_engine(Path(scratch),save_episode_files=False),n)
    proof=feedback.validate_bundle(folder,count=n)
    status("training",parameters=hp,changed=proof["n"],parent=source["adapter_sha256"],gpu=2,slot=slot)
    state,sha=feedback.fit(trial,hp)
    diagnostic=trial/"diagnostics/summary.json"
    def probes():
        status("evaluating_decision_turns",adapter_sha256=sha)
        feedback_eval.run(trial,sha)
        status("evaluating_1500",adapter_sha256=sha)
    if diagnostic.exists():
        r=read(diagnostic)
        if (r["adapter_sha256"]!=sha or r["parent"]!=source["adapter_sha256"] or
            r["fixed_prefix"]["archive"]!=digest(diagnostic.parent/"fixed-prefix.jsonl.gz") or
            r["heldout32"]["archive"]!=digest(diagnostic.parent/"heldout32.jsonl.gz")):
            raise ValueError("Unbound saved feedback diagnostics")
    status("evaluating_1500",optimizer_steps=state["step"],adapter_sha256=sha)
    scores=bench.validate(trial,sha,command,during_serving=None if diagnostic.exists() else probes)
    write(trial/"metrics.json",{**scores,"parameters":hp,"round":FEEDBACK_CYCLE,"slot":slot,"optimizer_steps":state["step"],
          "parent_sha256":source["adapter_sha256"],"adapter_sha256":sha,"train_loss":state["train_metrics"]["train_loss"]})
    result=compare(trial,sha,proof)
    status("completed",correct=result["treatment"]["correct"],premature=result["treatment"]["premature"],n=1500,
           fitted=proof["n"],comparison=str(trial/"comparison.json"))


def run():
    if RUN!=TASK:raise RuntimeError("Start the independent three-shot Docker run")
    verify_docker_gpu()
    provenance=TASK/"provenance";provenance.mkdir(exist_ok=True)
    for name in ("ktl_train.py","policy1500"):
        path=provenance/name;source=BASE/"provenance"/name
        if not path.exists():path.symlink_to(source,target_is_directory=source.is_dir())
        if path.resolve(strict=True)!=source.resolve(strict=True):raise ValueError("Unrecognized historical input")
    driver=provenance/"ktl_train.py"
    if digest(driver)!="7ae4d6e8f9bd598ed3af2bb4cba9fa3864dd7354061c24cd4cf38b2b4b97f5dd":
        raise ValueError("The anchor trainer changed")
    # The original search and follow-up share a physical GPU. Children retain the same lock.
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        if ALPHA_ONLY:
            if (CAMPAIGN/"design.json").is_file():
                from feedback_cycle import run_campaign
                return run_campaign()
            return feedback_run()
        if not (TASK/"dataset").exists():
            prepare_edits()
            status("rechecking_fitted_data")
            with tempfile.TemporaryDirectory(prefix="ktl-cot-build-") as scratch:
                build(load_engine(Path(scratch),save_episode_files=False))
        ident=read(TASK/"identity.json")
        if ident["reference"]!=read(ANCHOR/"fit/adapter-manifest.json")["adapter_model.safetensors"]["sha256"]:
            raise ValueError("The archived anchor has a different identity")
        proof=verified_dataset()
        data.SOURCE=TASK/"dataset";data.DATA=TASK/"views"
        order=read(data.SOURCE/"data/train-order.json")
        freeze(data.DATA/"train-order.json",order)
        folder=round_dir(1);trial=trial_dir(folder,1)
        hp=ident["parameters"]
        atomic_text(trial/"parameters.py",params_text(hp))
        status("training",parameters=hp,changed=proof["changed"],gpu=2)
        state,sha=training(folder,trial,{"slot":1},driver)
        if read(trial/"fit/run_config.json")["data"]["splits"]["train"]["index_sha256"]!=read(data.SOURCE/"data/READY.json")["splits"]["train"]["index_sha256"]:
            raise ValueError("Trainer consumed a different sequence of examples")
        status("evaluating_1500",optimizer_steps=state["step"],adapter_sha256=sha)
        summary=bench.validate(trial,sha,command)
        write(trial/"metrics.json",{**summary,"parameters":hp,"adapter_sha256":sha,"optimizer_steps":state["step"],
              "train_seconds":state["train_metrics"]["train_runtime"],"train_loss":state["train_metrics"]["train_loss"]})
        status("checking_paired_results")
        result=compare(trial,sha)
        status("completed",correct=result["treatment"]["correct"],premature=result["treatment"]["premature"],n=1500)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prime",action="store_true");mode.add_argument("--run",action="store_true")
    mode.add_argument("--feedback-cycle-worker",action="store_true");args=parser.parse_args()
    if args.prime:prime()
    else:
        try:
            if args.feedback_cycle_worker:
                from feedback_cycle import design,run_cycle
                fd=int(os.environ["SEARCH_LOCK_FD"])
                if (not ALPHA_ONLY or read(CAMPAIGN/"design.json")!=design() or
                        not os.path.samestat(os.fstat(fd),(BASE/"controller.lock").stat())):
                    raise RuntimeError("Feedback worker requires the campaign GPU lock")
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                verify_docker_gpu()
                run_cycle(feedback_run)
            else:run()
        except Exception as exc:
            current=read(TASK/"status.json") if (TASK/"status.json").is_file() else {}
            write(TASK/"failure.json",{"utc":utc(),"stage":current,"error":repr(exc),"trace":traceback.format_exc()})
            raise
