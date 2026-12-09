"""Isolated KTL Process Reward GRPO, queued behind the existing single-GPU controller."""
import argparse
import fcntl
import os
import tempfile
import traceback
from pathlib import Path

import benchmark1500 as bench
from common import CFG, ROOT, RUN, FOLLOWUP_MODE, digest, read, utc, write
from error_mining import status
from experiment import command
from machine import cuda_idle, environment, verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from process_rewards import HP, VERSION, require
from process_rollout import RECOVERY, collect, prepare
from retention import owned_path, seal_adapter
from sequential_data import ORIGINAL, initial_parent
from sequential_trials import compact, matched_panel
from shared import freeze
from train_replay import load_engine

BATCHES = HP["questions"]//HP["questions_per_batch"]


def binding(model):
    adapter = Path(model["adapter"])
    require(adapter == Path(model["trial"])/"fit/final_adapter", "Unexpected model path")
    saved = read(adapter.parent/"adapter-manifest.json")
    require(seal_adapter(adapter) == saved and saved["adapter_model.safetensors"]["sha256"] == model["adapter_sha256"],
            "Unbound parent checkpoint")
    return {"parent_adapter":str(adapter), "parent_sha256":model["adapter_sha256"],
            "parent_config_sha256":saved["adapter_config.json"]["sha256"]}


def release(model, optimizer_sha, *, keep_adapter=False):
    """Retire only this GRPO run's superseded checkpoints. No symlinks, alpha or prior experiments."""
    trial = Path(model["trial"])
    bench.job_for(trial)
    require(trial.name == "01", "Unowned checkpoint")
    fit = owned_path(RUN, trial/"fit")
    state = read(fit/"status.json")
    require(state["sha256"] == model["adapter_sha256"] and state["optimizer_sha256"] == optimizer_sha,
            "Mismatched retired checkpoint")
    optimizer = owned_path(RUN, fit/"optimizer.pt")
    if optimizer.exists():
        require(digest(optimizer) == optimizer_sha, "Unowned optimizer")
        optimizer.unlink()
    adapter = owned_path(RUN, fit/"final_adapter")
    if not keep_adapter and adapter.exists():
        manifest = read(fit/"adapter-manifest.json")
        require(str(adapter) == model["adapter"] and
                manifest["adapter_model.safetensors"]["sha256"] == model["adapter_sha256"], "Unowned adapter")
        # A crash during cleanup may leave a subset. Check every remaining entry before deletion.
        files = list(adapter.iterdir())
        require(all(not f.is_symlink() and f.is_file() and f.name in manifest
                    and digest(f) == manifest[f.name]["sha256"] for f in files), "Unexpected files in retired adapter")
        for f in files:
            f.unlink()
        adapter.rmdir()
    freeze(fit/"retention.json", {"optimizer_removed":True, "adapter_kept":keep_adapter,
                                  "adapter_sha256":model["adapter_sha256"]})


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
    summary = collect(engine, records, parent, index, trial, ids)
    result = dict(before=parent, after=parent, ids=ids, initial_steps=steps, steps=steps, optimizer=optimizer_sha,
                  rollouts=summary["sha256"], active=summary["active"], experiment=digest(RUN/"experiment.json"))
    if not summary["active"]:
        return freeze(checkpoint, result)
    driver = ROOT/"src/process_grpo.py"
    contract = dict(protocol=VERSION, hp=HP, ids=ids, index=index, policy=policy, reference=initial,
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


def compare(alpha, candidate, steps, active):
    status("evaluation_1500", adapter=candidate["adapter_sha256"], steps=steps, active_groups=active)
    result = bench.validate(Path(candidate["trial"]), candidate["adapter_sha256"], command)
    status("matched_comparison", steps=steps)
    panel = bench.cases()
    long_ids = set(read(ORIGINAL/"design.json")["long_ids"])
    after = compact(candidate)
    before = compact(alpha)
    scores = matched_panel(panel, long_ids, before, after)
    require(scores["all1500"]["correct"] == [1398, result["correct"]]
            and scores["all1500"]["early"] == [73, result["premature"]] and result["n"] == 1500,
            "Historical benchmark does not match")
    c = RECOVERY/"comparison-1500.json"
    recovery = None
    if c.exists() and (RECOVERY/"complete.json").exists():
        sft = read(c)
        require(digest(c) == read(RECOVERY/"complete.json")["comparison_sha256"]
                and sft["baseline"] == alpha and sft["cases_sha256"] == bench.CASE_SHA, "Invalid recovery comparison")
        recovery = matched_panel(panel, long_ids, compact(sft["candidate"]), after)
    report = dict(baseline=alpha, candidate=candidate, cases_sha256=bench.CASE_SHA, baseline_reused=True,
                  comparison=scores, recovery_sft_vs_grpo=recovery, protocol=VERSION, parameters=HP,
                  active_groups=active, tied_groups=HP["questions"]-active, steps=steps, promoted=False,
                  membership=read(RUN/"selection.json")["mode"],
                  fixed=[k for k in before if not before[k]["ok"] and after[k]["ok"]],
                  regressed=[k for k in before if before[k]["ok"] and not after[k]["ok"]])
    freeze(RUN/"comparison-1500.json", report)
    freeze(RUN/"complete.json", dict(comparison_sha256=digest(RUN/"comparison-1500.json"),
                                   n=1500, candidate=candidate["adapter_sha256"]))
    status("completed", comparison=scores["all1500"], long168=scores["long168"], active=active, steps=steps,
           promoted=False)


def run():
    require(FOLLOWUP_MODE == "process_grpo" and RUN == ROOT/"runs/alpha-process-grpo-100"
            and CFG["gpu_indices"] == [2] and CFG["max_new_tokens"] == HP["max_new"], "Wrong experiment mode")
    verify_docker_gpu()
    if (RUN/"complete.json").exists():
        require(read(RUN/"complete.json")["comparison_sha256"] == digest(RUN/"comparison-1500.json"),
                "Existing report failed verification")
        return
    status("queued_for_gpu2", gpu=2, prior_run=RECOVERY.name)
    # The SFT controller holds this inode through model changes and evaluation. Never infer idleness from VRAM alone.
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.environ["SEARCH_LOCK_FD"] = str(lock.fileno())
        status("verifying_policy_and_split", gpu=2)
        for f in ("ktl_train.py","policy1500"):
            link_frozen(RUN/"provenance"/f, BASE/"provenance"/f)
        alpha = initial_parent()
        initial = binding(alpha)
        code = ["src/process_grpo.py","src/feedback_trainer.py","src/policy_decisions.py","src/benchmark1500.py",
                "refinement/process_rewards.py","refinement/process_rollout.py","refinement/train_replay.py",
                "refinement/error_mining.py","refinement/sequential_trials.py","ops/grpo_run.py"]
        require(read(RECOVERY/"experiment.json")["cases_sha256"] == bench.CASE_SHA, "Changed test split")
        freeze(RUN/"experiment.json", {"protocol":VERSION, "hp":HP, "alpha":alpha, "gpu":2,
               "code":{name:digest(ROOT/name) for name in code}, "benchmark":bench.CASE_SHA,
               "engine":bench.EVAL_SHA, "source":"train", "sampled_logprobs":"processed_logprobs",
               "test_feedback":False, "prompt_unchanged":True, "promote":False})
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine = load_engine(Path(tmp),save_episode_files=False)
            engine.backend.data()
            cohort, records = prepare(engine,alpha)
            parent, optimizer, steps, active = alpha, None, 0, 0
            for i in range(1, BATCHES+1):
                ids = cohort["ids"][(i-1)*HP["questions_per_batch"]:i*HP["questions_per_batch"]]
                result = train_or_resume(i, ids, parent, initial, optimizer, steps, engine, records)
                if parent != alpha and result["after"] != parent:
                    release(parent, optimizer)
                parent, optimizer, steps = result["after"], result["optimizer"], result["steps"]
                active += result["active"]
                status("batch_checked", batch=i, steps=steps, informative=active)
            if not steps:
                status("no_relative_signal", paths=HP["questions"]*HP["group_size"], steps=0)
                return
            binding(parent)
            release(parent, optimizer, keep_adapter=True)
            compare(alpha, parent, steps, active)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, action="store_true")
    parser.parse_args()
    try:
        run()
    except Exception as exc:
        if FOLLOWUP_MODE == "process_grpo":
            write(RUN/"last-error.json",{"time":utc(), "error":str(exc), "traceback":traceback.format_exc()})
        raise
