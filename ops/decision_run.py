"""A = signed incumbent. Compare B/C/D independently, never train on the panel.
The GPU lock is held across all model swaps. No production endpoint is changed.
"""
import argparse
import fcntl
import os
import sys
import tempfile
import traceback
from pathlib import Path

import benchmark1500 as bench
from common import CFG, ROOT, RUN, FOLLOWUP_MODE, digest, read, utc, write
from decision_data import prepare
from decision_grpo import ANCHOR_KL, BRANCH_WEIGHT, STEPS
from decision_rewards import VERSION, ARMS, LIMIT, WEIGHTS, diagnostic_metrics, gate
from decision_sampling import collect
from error_mining import status
from experiment import command
from grpo_run import binding
from machine import cuda_idle, environment, verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from process_rewards import HP, require
from retention import owned_path, seal_adapter
from sequential_data import ORIGINAL, initial_parent, predictions
from sequential_trials import compact, matched_panel
from shared import freeze
from train_replay import load_engine


def experiment(alpha):
    source = read(ROOT/"runs/alpha-grpo-retry-10/campaign.json")
    files = {k:v for k,v in source["code"].items() if k!="src/common.py"}
    require(all(digest(ROOT/k)==v for k,v in files.items()),"Pinned previous code changed")
    for f in ("src/common.py","ops/decision_run.py","src/decision_grpo.py","refinement/decision_rewards.py",
              "refinement/decision_data.py","refinement/decision_sampling.py","ops/docker_run.py","src/policy_client.py"):
        files[f]=digest(ROOT/f)
    return dict(protocol=VERSION,alpha=alpha,alpha_reused=True,arms=list(ARMS),hp=HP,
                weights=WEIGHTS,quota=LIMIT,anchor_kl=ANCHOR_KL,branch_weight=BRANCH_WEIGHT,
                reference="frozen_alpha",loss="component_grpo_plus_conditional_two_choice_grpo",
                pair_scope="20 paired before/after units from the 50 failed train tasks",actor="single_frozen_batch",
                steps=STEPS,training_split="train",panel_training=False,evaluate_after_each=1500,seed=42,
                gate="net>0; fewer early / unsupported-and-missing / long misses; retain>=99%; no excess or unreadable increase",
                unchanged_prompt=True,benchmark=bench.CASE_SHA,engine=bench.EVAL_SHA,gpu=2,
                deploy=False,image=CFG["docker_image"],sources=files)


def trial_dir(arm):
    return RUN/f"round-{ARMS.index(arm)+1:02d}/trials/01"


def fit(arm,alpha):
    trial = trial_dir(arm)
    trial.mkdir(parents=True,exist_ok=True)
    driver = ROOT/"src/decision_grpo.py"
    freeze(trial/"contract.json",dict(protocol=VERSION,arm=arm,hp=HP,steps=STEPS,alpha=binding(alpha),
           driver=digest(driver),experiment=digest(RUN/"experiment.json"),states=digest(RUN/"states.json.gz"),
           samples=digest(RUN/"draws.json.gz")))
    out = trial/"fit"
    state = out/"status.json"
    if not state.exists() or read(state)["stage"]!="completed":
        status("training",arm=arm,steps=STEPS,completed_arms=ARMS.index(arm))
        cuda_idle([2])
        args = [CFG["train_python"],"-B","-u",str(driver),"--arm",arm]
        proc = command(args,ROOT/"runtime/train/work",environment(CFG["gpu_uuids"],"train"),out/"train.log")
        if proc.wait():
            raise RuntimeError("Training failure in "+arm+"\n"+(out/"train.log").read_text(errors="replace")[-1400:])
    saved = read(state)
    require(saved["stage"]=="completed" and saved["step"]==STEPS and saved["arm"]==arm
            and saved["contract"]==digest(trial/"contract.json") and saved["parent"]==alpha["adapter_sha256"],
            "Truncated training or a non-alpha parent")
    model = dict(trial=str(trial),adapter=str(out/"final_adapter"),adapter_sha256=saved["sha256"])
    binding(model)
    return model


def compare(arm,alpha,panel,long_ids,base,base_extra):
    model = fit(arm,alpha)
    trial = trial_dir(arm)
    status("evaluation_1500",arm=arm,adapter=model["adapter_sha256"],completed_arms=ARMS.index(arm))
    proof = bench.validate(trial,model["adapter_sha256"],command)
    after = compact(model)
    table = matched_panel(panel,long_ids,base,after)
    require(table["all1500"]["correct"]==[1398,proof["correct"]] and proof["n"]==1500 and
            table["all1500"]["early"]==[73,proof["premature"]],"Cannot verify matched scores")
    metrics = [base_extra,diagnostic_metrics(panel,predictions(model["trial"]))]
    return freeze(trial/"comparison-1500.json",dict(arm=arm,candidate=model,baseline=alpha,comparison=table,
             additional=metrics,gate=gate(table,metrics),n=1500,steps=STEPS,panel=bench.CASE_SHA,
             corrections=[k for k in base if not base[k]["ok"] and after[k]["ok"]],
             regressions=[k for k in base if base[k]["ok"] and not after[k]["ok"]],
             predictions=digest(trial/"policy1500/episodes.jsonl.gz"),experiment=digest(RUN/"experiment.json")))


def select(reports):
    require([r["arm"] for r in reports]==list(ARMS) and all(r["n"]==1500 and
            r["gate"]==gate(r["comparison"],r["additional"]) for r in reports),"Incomplete matched arms")
    winners = [r for r in reports if r["gate"]["eligible"]]
    def order(r):
        a=r["comparison"]["all1500"]
        return a["correct"][1],-a["regressed"],-a["early"][1],-r["additional"][1]["false_done"]
    return max(winners,key=order)["arm"] if winners else "A"


def retire(arm,record):
    """Clean up only this experiment's own signed non-winning adapter files."""
    trial = trial_dir(arm)
    model = read(trial/"comparison-1500.json")["candidate"]
    path = owned_path(RUN,trial/"fit/final_adapter")
    require(record["winner"]!=arm and record["reports"][arm]==digest(trial/"comparison-1500.json")
            and model["adapter"]==str(path) and model["trial"]==str(trial)
            and model["adapter_sha256"]!=record["incumbent"]["adapter_sha256"]
            and digest(trial/"policy1500/episodes.jsonl.gz")==read(trial/"comparison-1500.json")["predictions"],
            "Unowned weights or incomplete panel")
    manifest = read(path.parent/"adapter-manifest.json")
    require(manifest["adapter_model.safetensors"]["sha256"]==model["adapter_sha256"],"Wrong adapter")
    intent = trial/"retiring.json"
    if not intent.exists():
        require(seal_adapter(path)==manifest,"Changed retirement files")
    freeze(intent,{"adapter":model["adapter_sha256"],"manifest":digest(path.parent/"adapter-manifest.json")})
    if path.exists():
        files = list(path.iterdir())
        require(all(f.is_file() and not f.is_symlink() and f.name in manifest and
                    digest(f)==manifest[f.name]["sha256"] for f in files),"Unexpected retirement file")
        for f in files:
            f.unlink()
        path.rmdir()
    freeze(trial/"retired.json",read(intent))


def finish():
    decision = read(RUN/"decision.json")
    reports = [read(trial_dir(a)/"comparison-1500.json") for a in ARMS]
    require(select(reports)==decision["winner"] and all(decision["reports"][a]==
            digest(trial_dir(a)/"comparison-1500.json") for a in ARMS),"Decision changed")
    picked = initial_parent() if decision["winner"]=="A" else reports[ARMS.index(decision["winner"])]["candidate"]
    require(picked==decision["incumbent"],"Unexpected incumbent")
    binding(picked)
    for item in reports:
        if item["candidate"]["adapter_sha256"]!=picked["adapter_sha256"]:
            retire(item["arm"],decision)
    freeze(RUN/"complete.json",dict(decision=digest(RUN/"decision.json"),winner=decision["winner"],
           new_evaluations=4500,baseline_reused=1500,production_deployed=False))
    status("completed",winner=decision["winner"],completed_arms=3,summary=decision["summary"])


def run():
    require(FOLLOWUP_MODE=="process_grpo" and RUN==ROOT/"runs/alpha-grpo-decision" and
            CFG["gpu_indices"]==[2] and len(CFG["gpu_uuids"])==1 and CFG["max_new_tokens"]==HP["max_new"],
            "Isolated decision container required")
    verify_docker_gpu()
    owned_path(ROOT,RUN)
    alpha = initial_parent()
    freeze(RUN/"experiment.json",experiment(alpha))
    for name in ("ktl_train.py","policy1500"):
        link_frozen(RUN/"provenance"/name,BASE/"provenance"/name)
    if (RUN/"decision.json").exists():
        return finish()
    binding(alpha)
    status("verifying_train_states",gpu=2)
    panel = bench.cases()
    long_ids = set(read(ORIGINAL/"design.json")["long_ids"])
    base = compact(alpha)
    extra = diagnostic_metrics(panel,predictions(alpha["trial"]))
    baseline = matched_panel(panel,long_ids,base,base)
    require(baseline["all1500"]["correct"]==[1398,1398] and baseline["all1500"]["early"]==[73,73],
            "Unexpected baseline predictions")
    freeze(RUN/"baseline.json",dict(alpha=alpha,extra=extra,metrics=baseline,sha256=bench.CASE_SHA))
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        engine = load_engine(Path(tmp),save_episode_files=False)
        engine.backend.data()
        states = prepare(engine,alpha)
    # CPU preflight may overlap the old campaign. GPU work starts only after the lock is transferred.
    status("queued_for_gpu2",quota=LIMIT,alpha=alpha["adapter_sha256"])
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            # The engine keeps a live output path for its worker. All MCP data remains on train.
            engine.OUT=Path(tmp)
            collect(engine,states,alpha)
        del states,engine
        reports=[]
        for arm in ARMS:
            require(read(RUN/"experiment.json")==experiment(alpha),"Training code changed")
            row=compare(arm,alpha,panel,long_ids,base,extra)
            reports.append(row)
            write(RUN/"progress.json",dict(completed=[r["arm"] for r in reports],
                  scores={r["arm"]:r["comparison"]["all1500"] for r in reports}))
        winner=select(reports)
        incumbent=alpha if winner=="A" else reports[ARMS.index(winner)]["candidate"]
        freeze(RUN/"decision.json",dict(winner=winner,incumbent=incumbent,production_deployed=False,
            reports={a:digest(trial_dir(a)/"comparison-1500.json") for a in ARMS},
            summary={r["arm"]:dict(all1500=r["comparison"]["all1500"],long168=r["comparison"]["long168"],
                diagnostic=r["additional"][1],gate=r["gate"]) for r in reports}))
        finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    try:
        run()
    except Exception as e:
        if RUN==ROOT/"runs/alpha-grpo-decision":
            write(RUN/"last-error.json",dict(time=utc(),error=str(e),traceback=traceback.format_exc()))
        raise
