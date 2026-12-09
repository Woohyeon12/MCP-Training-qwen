"""GPU 2 전용. 초기 실험이 평가를 마친 뒤 승자 모델의 새 오답으로 10주기를 이어간다."""
import argparse
import fcntl
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import benchmark1500 as bench
from common import (CFG, FOLLOWUP_MODE, GRPO_CYCLE, GRPO_HOME, ROOT, RUN, data_digest,
                    digest, read, utc, write)
from error_mining import status
from grpo_mining import CYCLES, TARGET, SEED_RUN, folder, mine
from grpo_run import BATCHES, binding, compare, release
from grpo_retry import PROTOCOL, TIERS, collect_retry
from experiment import command
from machine import cuda_idle, environment, verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from process_rewards import HP, VERSION, require
from process_rollout import RECOVERY
from retention import owned_path, seal_adapter
from sequential_data import ORIGINAL, initial_parent
from sequential_trials import compact, matched_panel
from shared import freeze
from train_replay import load_engine


def configuration():
    # 기존 10배치의 채점기·가중치·출력 규약을 유지한다. 새 선발 로직은 별도로 고정한다.
    seed = read(SEED_RUN/"experiment.json")
    require(seed["protocol"]==VERSION and seed["hp"]==HP and seed["alpha"]==initial_parent()
            and seed["benchmark"]==bench.CASE_SHA and seed["engine"]==bench.EVAL_SHA
            and seed["gpu"]==2 and not seed["test_feedback"] and seed["prompt_unchanged"]
            and BATCHES==10 and TARGET==100 and HP["group_size"]==4, "Seed configuration mismatch")
    require(all(digest(ROOT/name)==sha for name,sha in seed["code"].items()), "Seed training code changed")
    extras = ("refinement/grpo_retry.py","ops/grpo_chain.py","refinement/grpo_mining.py","src/common.py","refinement/balanced_tasks.py",
              "refinement/balanced_extra.py","refinement/balanced_gate.py","refinement/error_correction.py",
              "refinement/qa_panel.py","src/machine.py","src/retention.py","config/experiment.json")
    return dict(protocol=VERSION,cycles=CYCLES,questions=TARGET,batches=BATCHES,hp=HP,
                seed_experiment=digest(SEED_RUN/"experiment.json"),seed_selection=digest(SEED_RUN/"selection.json"),
                heldout=digest(RECOVERY/"holdout.json"),engine=bench.EVAL_SHA,benchmark=bench.CASE_SHA,
                code={**seed["code"],**{n:digest(ROOT/n) for n in extras}},gpu=2,
                starting_policy="strictly_better_incumbent",retry_protocol=PROTOCOL,tiers=list(TIERS),
                loss_scope="sampled_pivot_only",selection_rule="strict_gain_on_same_1500",kl_reference=seed["alpha"]["adapter_sha256"],
                optimizer="restart_at_cycle_boundary",controls=0,split="train",test_feedback=False,
                evaluate_after_each=1500,promote_in_campaign=True,production_deploy=False)


def verified_report(base):
    """10배치와 1,500문항 평가 기록을 함께 확인한 뒤에만 다음 모델로 넘긴다."""
    done = read(base/"complete.json")
    path = base/"comparison-1500.json"
    require(done["n"]==1500 and done["comparison_sha256"]==digest(path),"Missing or incomplete evaluation")
    report = read(path)
    model = report["candidate"]
    results = [read(base/f"round-{b:02d}/trials/01/finished.json") for b in range(1,BATCHES+1)]
    cohort = read(base/"selection.json")
    require(len(set(cohort["ids"]))==TARGET and [i for r in results for i in r["ids"]]==cohort["ids"]
            and all(r["experiment"]==digest(base/"experiment.json") for r in results)
            and all(a["after"]==b["before"] and a["steps"]==b["initial_steps"] for a,b in zip(results,results[1:]))
            and results[-1]["after"]==model and results[-1]["steps"]==report["steps"]>=0
            and done["candidate"]==model["adapter_sha256"] and report["cases_sha256"]==bench.CASE_SHA
            and report["comparison"]["all1500"]["n"]==1500 and report["baseline"]==initial_parent()
            and not report["promoted"], "Invalid GRPO handoff")
    if not report["steps"]:
        require(base!=SEED_RUN and report.get("evaluation_reused") and not report["active_groups"]
                and all(r["before"]==r["after"]==model and r["active"]==0 for r in results),
                "Invalid no-update handoff")
        return report
    require(Path(model["trial"]) in [base/f"round-{b:02d}/trials/01" for b in range(1,BATCHES+1)]
            and Path(model["adapter"])==Path(model["trial"])/"fit/final_adapter", "Unexpected candidate location")
    return report


def choose(parent,candidate,table):
    """The only evaluation signal used to keep a policy is a positive matched correct-count delta."""
    before,after = table["correct"]
    require(table["n"]==1500 and all(type(x) is int and 0<=x<=1500 for x in (before,after))
            and after-before==table["net"]==table["fixed"]-table["regressed"], "Invalid paired scores")
    require(parent!=candidate or before==after,"Unchanged weights cannot gain points")
    return candidate if after>before else parent


def initial_winner():
    report=verified_report(SEED_RUN)
    panel=report["comparison"]["all1500"]
    require(panel["correct"][0]==1398 and panel["early"][0]==73, "Changed SFT baseline")
    return choose(report["baseline"],report["candidate"],panel),max(panel["correct"])


def lineage(limit):
    last,correct=initial_winner()
    lines=[]
    for n in range(1,limit+1):
        base=folder(n)
        if not (base/"sealed.json").exists():
            break
        seal=read(base/"sealed.json")
        report=verified_report(base)
        paired=read(base/"vs-parent.json")
        table=paired["all1500"]
        candidate=report["candidate"]
        winner=choose(last,candidate,table)
        require(seal["cycle"]==n and seal["parent"]==last and seal["selected"]==TARGET
                and read(base/"experiment.json")["parent"]==last
                and seal["selection_sha256"]==digest(base/"selection.json")
                and seal["paired_sha256"]==digest(base/"vs-parent.json")
                and seal["comparison_sha256"]==digest(base/"comparison-1500.json")
                and seal["candidate"]==candidate and seal["incumbent"]==winner
                and seal["accepted"]==(last!=winner) and seal["all1500"]==table
                and seal["long168"]==paired["long168"] and table["correct"][0]==correct
                and report["comparison"]["all1500"]["correct"]==[1398,table["correct"][1]],
                "Broken or inconsistent campaign record")
        last,correct=winner,max(table["correct"])
        lines.append(seal)
    return last,correct,lines


def start_model(index):
    require(1<=index<=CYCLES,"Cycle outside campaign")
    parent,_,lines=lineage(index-1)
    require(len(lines)==index-1, "Unsealed predecessor")
    binding(parent)
    return parent


def no_update(alpha,first):
    # A fully tied cycle has unchanged weights. Verify the existing 1,500 predictions and reuse them.
    paired=matched_panel(bench.cases(),set(read(ORIGINAL/"design.json")["long_ids"]),compact(alpha),compact(first))
    freeze(RUN/"comparison-1500.json",dict(candidate=first,baseline=alpha,cases_sha256=bench.CASE_SHA,
           steps=0,active_groups=0,promoted=False,comparison=paired,evaluation_reused=True))
    freeze(RUN/"complete.json",dict(comparison_sha256=digest(RUN/"comparison-1500.json"),n=1500,
           candidate=first["adapter_sha256"]))


def train_or_resume(index, ids, parent, initial, optimizer_sha, steps, engine, records):
    trial = RUN/f"round-{index:02d}/trials/01"
    trial.mkdir(parents=True, exist_ok=True)
    checkpoint = trial/"finished.json"
    if checkpoint.exists():
        result = read(checkpoint)
        require(result["before"] == parent and result["ids"] == ids and result["initial_steps"] == steps
                and result["rollouts"] == digest(trial/"rollouts.json.gz")
                and result["experiment"] == digest(RUN/"experiment.json"), "Stale GRPO batch")
        return result
    policy = binding(parent)
    summary = collect_retry(engine, records, parent, index, trial, ids)
    result = dict(before=parent, after=parent, ids=ids, initial_steps=steps, steps=steps, optimizer=optimizer_sha,
                  rollouts=summary["sha256"], active=summary["active"], experiment=digest(RUN/"experiment.json"))
    if not summary["active"]:
        return freeze(checkpoint, result)
    driver = ROOT/"src/process_grpo.py"
    contract = dict(protocol=VERSION, retry_protocol=PROTOCOL, hp=HP, ids=ids, index=index, policy=policy, reference=initial,
                    prior_steps=steps, optimizer_sha256=optimizer_sha, experiment=result["experiment"],
                    fit_sha256=digest(driver), rollout_sha256=summary["sha256"])
    freeze(trial/"contract.json", contract)
    fit = trial/"fit"
    state = fit/"status.json"
    if not state.exists() or read(state).get("stage") != "completed":
        status("grpo_training", batch=index, groups=summary["active"], prior_steps=steps)
        cuda_idle([2])
        args = [CFG["train_python"],"-B","-u",str(driver),"--batch",str(index)]
        proc = command(args,ROOT/"runtime/train/work",environment(CFG["gpu_uuids"],"train"),fit/"train.log")
        if proc.wait():
            tail = (fit/"train.log").read_text(errors="replace")[-1200:]
            raise RuntimeError("GRPO training failed in batch "+str(index)+"\n"+tail)
    saved = read(state)
    require(saved["stage"] == "completed" and saved["parent"] == policy["parent_sha256"]
            and saved["reference"] == initial["parent_sha256"] and saved["step"] == steps+(summary["active"]+4)//5
            and saved["active_groups"] == summary["active"] and saved["optimizer_sha256"] == digest(fit/"optimizer.pt"),
            "Incomplete gradient update")
    new = dict(trial=str(trial), adapter=str(fit/"final_adapter"), adapter_sha256=saved["sha256"])
    binding(new)
    result.update(after=new, steps=saved["step"], optimizer=saved["optimizer_sha256"])
    return freeze(checkpoint, result)


def fit(engine,parent,reference,selection,records):
    # 상위 주기의 시작 모델은 보존한다. 한 주기 안에서는 AdamW 상태와 가중치를 함께 잇는다.
    first = parent
    opt, steps, active = None,0,0
    size = HP["questions_per_batch"]
    require(len(records)==len(set(selection["ids"]))==TARGET and set(records)==set(selection["ids"])
            and selection["errors"]==TARGET and selection["controls"]==0
            and selection["reviewed_parent"]==first["adapter_sha256"], "Not a fresh 100-error cohort")
    for i in range(1,BATCHES+1):
        ids = selection["ids"][(i-1)*size:i*size]
        result = train_or_resume(i,ids,parent,reference,opt,steps,engine,records)
        if parent!=first and result["after"]!=parent:
            release(parent,opt)
        parent,opt,steps = result["after"],result["optimizer"],result["steps"]
        active += result["active"]
        status("batch_checked",cycle=GRPO_CYCLE,batch=i,steps=steps,informative=active)
    if not steps:
        require(parent==first and active==0,"Inconsistent skipped cycle")
        return first,0,0
    require(parent!=first,"Missing trained candidate")
    binding(parent)
    release(parent,opt,keep_adapter=True)
    return parent,steps,active


def worker():
    require(RUN==folder(GRPO_CYCLE) and 1<=GRPO_CYCLE<=CYCLES and "SEARCH_LOCK_FD" in os.environ,
            "Missing GRPO worker scope")
    lock = os.fstat(int(os.environ["SEARCH_LOCK_FD"]))
    require(os.path.samestat(lock,(BASE/"controller.lock").stat()), "Not the GPU controller lock")
    cfg = configuration()
    require(read(GRPO_HOME/"campaign.json")==cfg, "Campaign changed")
    first = start_model(GRPO_CYCLE)
    alpha = initial_parent()
    reference = binding(alpha)
    RUN.mkdir(exist_ok=True)
    for f in ("ktl_train.py","policy1500"):
        link_frozen(RUN/"provenance"/f,BASE/"provenance"/f)
    freeze(RUN/"experiment.json",dict(**cfg,cycle=GRPO_CYCLE,alpha=alpha,parent=first,
                                      previous=digest(folder(GRPO_CYCLE-1)/"comparison-1500.json")))
    if not (RUN/"complete.json").exists():
        status("checking_train_sources",cycle=GRPO_CYCLE,parent=first["adapter_sha256"])
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine = load_engine(Path(tmp),save_episode_files=False)
            engine.backend.data()
            group,records = mine(engine,first)
            model,steps,active = fit(engine,first,reference,group,records)
        if steps:
            compare(alpha,model,steps,active)
        else:
            no_update(alpha,first)
    report = verified_report(RUN)
    candidate = report["candidate"]
    binding(candidate)
    sel = read(RUN/"selection.json")
    require(sel["reviewed_parent"]==first["adapter_sha256"] and sel["errors"]==TARGET
            and read(RUN/"round-01/trials/01/finished.json")["before"]==first, "Parent lineage mismatch")
    paired = matched_panel(bench.cases(),set(read(ORIGINAL/"design.json")["long_ids"]),compact(first),compact(candidate))
    freeze(RUN/"vs-parent.json",paired)
    incumbent=choose(first,candidate,paired["all1500"])
    paths=sum(read(RUN/f"round-{i:02d}/trials/01/rollout-summary.json")["paths"] for i in range(1,BATCHES+1))
    freeze(RUN/"sealed.json",dict(incumbent=incumbent,accepted=incumbent!=first,paths=paths,
           cycle=GRPO_CYCLE,parent=first,candidate=candidate,steps=report["steps"],
           selection_sha256=digest(RUN/"selection.json"),comparison_sha256=digest(RUN/"comparison-1500.json"),
           paired_sha256=digest(RUN/"vs-parent.json"),active=report["active_groups"],screened=sel["screened"],
           all1500=paired["all1500"],long168=paired["long168"],selected=sel["errors"]))
    status("completed",cycle=GRPO_CYCLE,accepted=incumbent!=first,comparison=paired["all1500"],long168=paired["long168"])


def retire(i,model):
    """자체 생성한 주기 최종본만 정리한다. 외부 원본·초기 실험·점수 기록은 유지한다."""
    base = folder(i)
    require(1<=i<=CYCLES and base.parent==GRPO_HOME and read(base/"sealed.json")["candidate"]==model,
            "Cannot retire an external checkpoint")
    trial = Path(model["trial"])
    require(trial in [base/f"round-{b:02d}/trials/01" for b in range(1,BATCHES+1)]
            and Path(model["adapter"])==trial/"fit/final_adapter", "Unexpected cycle adapter")
    dest = owned_path(GRPO_HOME,Path(model["adapter"]))
    receipt = base/"retirement.json"
    if receipt.exists():
        require(read(receipt)["sha256"]==model["adapter_sha256"] and not dest.exists(), "Retired model changed")
        return
    manifest = read(dest.parent/"adapter-manifest.json")
    require(manifest["adapter_model.safetensors"]["sha256"]==model["adapter_sha256"], "Stale adapter")
    intent = base/"retiring.json"
    if not intent.exists():
        require(seal_adapter(dest)==manifest, "Cannot remove changed adapter")
    freeze(intent,dict(sha256=model["adapter_sha256"],manifest=data_digest(manifest)))
    if dest.exists():
        files = list(dest.iterdir())
        require(all(f.is_file() and not f.is_symlink() and f.name in manifest
                    and digest(f)==manifest[f.name]["sha256"] for f in files), "Unexpected weight file")
        for f in files:
            f.unlink()
        dest.rmdir()
    freeze(receipt,read(intent))


def history():
    """Replay winner decisions before retiring any rejected or superseded weights."""
    last,correct,lines=lineage(CYCLES)
    binding(last)
    best=next((v["cycle"] for v in reversed(lines) if v["accepted"]),0)
    record=dict(cycles=lines,best_cycle=best,incumbent=last,correct=correct,
                retained=[best] if best else [],production_deployed=False)
    write(GRPO_HOME/"history.json",record)
    for item in lines:
        if item["steps"] and item["candidate"]!=last:
            retire(item["cycle"],item["candidate"])
    return len(lines)


def run():
    require(RUN==GRPO_HOME and not GRPO_CYCLE and CFG["max_new_tokens"]==HP["max_new"], "Invalid controller")
    owned_path(ROOT,RUN)
    freeze(RUN/"campaign.json",configuration())
    status("queued_after_initial_grpo",target_cycles=CYCLES,predecessor=SEED_RUN.name)
    # 원래 학습과 평가의 자식 프로세스까지 잠금을 반납한 후에만 다음 작업이 실행된다.
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        position=history()
        for n in range(position+1,CYCLES+1):
            status("running_cycle",cycle=n,completed_cycles=n-1,target_cycles=CYCLES)
            env=dict(os.environ,KTL_GRPO_CYCLE=str(n),SEARCH_LOCK_FD=str(lock.fileno()))
            subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker"],
                           cwd=ROOT,env=env,pass_fds=(lock.fileno(),),check=True)
            require(history()==n,"Unsealed cycle")
        record=read(RUN/"history.json")
        freeze(RUN/"complete.json",dict(cycles=CYCLES,selected_questions=TARGET*CYCLES,
               trained_questions=sum(v["active"] for v in record["cycles"]),
               rollouts=sum(v["paths"] for v in record["cycles"]),history_sha256=digest(RUN/"history.json")))
        status("completed",completed_cycles=CYCLES,target_cycles=CYCLES,best_cycle=record["best_cycle"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",action="store_true")
    group.add_argument("--worker",action="store_true")
    args=parser.parse_args()
    try:
        require(FOLLOWUP_MODE=="process_grpo" and os.environ.get("KTL_GRPO_CHAIN")=="1"
                and CFG["gpu_indices"]==[2] and len(CFG["gpu_uuids"])==1, "Expected GPU 2 chain")
        verify_docker_gpu()
        (worker if args.worker else run)()
    except Exception as exc:
        if os.environ.get("KTL_GRPO_CHAIN")=="1" and RUN in (GRPO_HOME,folder(GRPO_CYCLE)):
            write(RUN/"last-error.json",{"time":utc(),"error":str(exc),"traceback":traceback.format_exc()})
        raise
