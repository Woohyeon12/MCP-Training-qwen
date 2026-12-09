"""Server-owned mixed GRPO pipeline. No GPU work before acquiring the existing project-wide lock."""
import fcntl,os,sys,tempfile,time,traceback
from pathlib import Path
from common import CFG, ROOT, RUN, FOLLOWUP_MODE, read, digest, write, utc
from error_mining import status
from experiment import command
from grpo_run import binding
from machine import cuda_idle, environment, verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from retention import owned_path, seal_adapter
from sequential_data import initial_parent
from shared import freeze
from train_replay import load_engine
import benchmark1500 as bench
from cohort import prepare
from compare import baseline, compare, MANIFEST, gate
from fit import TRIAL
from rollouts import collect
from rules import VERSION, CONFIG, SHA, PENALTY, AXES, require
from verify import replay_selected

HERE=Path(__file__).resolve().parent


def experiment(alpha):
    files={str(p.relative_to(ROOT)):digest(p) for p in HERE.glob("*.py")}
    # Bind the common runner and all local train/eval modules, including the container-only settings.
    for sub in ("src","refinement","ops"):
        files.update({str(p.relative_to(ROOT)):digest(p) for p in (ROOT/sub).glob("*.py")})
    return dict(protocol=VERSION,alpha=alpha,hp=CONFIG,weights=AXES,penalties=PENALTY,
                training_split="train",evaluation_training=False,observations="frozen train MCP",
                reward="v3 adjudication on sampled turn + verified conditional contrasts",
                actor="frozen alpha",anchor="correct call or stop on 100 prior successes",
                optimizer="single update, gradient accumulation over 200 distinct questions",
                panel=bench.CASE_SHA,engine=bench.EVAL_SHA,scorer=SHA,reference=MANIFEST,
                evaluate=1500,original_inference_prompts=True,gpu=2,deploy=False,
                image=CFG["docker_image"],sources=files)


def fit(alpha):
    driver=HERE/"fit.py"
    TRIAL.mkdir(parents=True,exist_ok=True)
    freeze(TRIAL/"contract.json",dict(protocol=VERSION,hp=CONFIG,alpha=binding(alpha),
        experiment=digest(RUN/"experiment.json"),states=digest(RUN/"states.json.gz"),
        samples=digest(RUN/"draws.json.gz"),driver=digest(driver)))
    out=TRIAL/"fit"
    progress=out/"status.json"
    if not progress.exists() or read(progress)["stage"]!="completed":
        status("training",gpu=2,questions=200,optimizer_steps=1,controls=100,errors=100)
        cuda_idle([2])
        proc=command([CFG["train_python"],"-B","-u",str(driver)],ROOT/"runtime/train/work",
                     environment(CFG["gpu_uuids"],"train"),out/"train.log")
        if proc.wait():
            raise RuntimeError("Training failed. "+(out/"train.log").read_text(errors="replace")[-1200:])
    saved=read(progress)
    require(saved["stage"]=="completed" and saved["step"]==1 and
            saved["contract"]==digest(TRIAL/"contract.json") and saved["parent"]==alpha["adapter_sha256"]
            and saved["metrics"]["unique_questions"]==200,"Wrong training receipt")
    model=dict(trial=str(TRIAL),adapter=str(out/"final_adapter"),adapter_sha256=saved["sha256"])
    binding(model)
    return model


def finish():
    """Only retire a rejected adapter under this trial after validating all scores and hashes."""
    d=read(RUN/"decision.json")
    path=RUN/"comparison-1500.json"
    r=read(path)
    require(d["comparison"]==digest(path) and r["experiment"]==digest(RUN/"experiment.json")
            and digest(TRIAL/"policy1500/episodes.jsonl.gz")==r["archive_sha"]
            and digest(RUN/"scores/candidate.json.gz")==r["score_sha"] and
            gate(r["table"],*r["diagnostics"])==r["gate"] and
            d["winner"]==("mixed200" if r["gate"]["eligible"] else "alpha") and
            d["incumbent"]==(r["candidate"] if r["gate"]["eligible"] else initial_parent()),
            "Incomplete decision")
    binding(d["incumbent"])
    if d["winner"]=="alpha":
        dest=owned_path(RUN,TRIAL/"fit/final_adapter")
        model=r["candidate"]
        require(model["adapter"]==str(dest) and model["adapter_sha256"]!=d["incumbent"]["adapter_sha256"]
                and model["trial"]==str(TRIAL),"Unexpected retirement target")
        manifest=read(dest.parent/"adapter-manifest.json")
        require(manifest["adapter_model.safetensors"]["sha256"]==model["adapter_sha256"],"Wrong weights")
        intent=TRIAL/"retire-intent.json"
        if not intent.exists():
            require(seal_adapter(dest)==manifest,"Adapter changed")
        freeze(intent,dict(adapter=model["adapter_sha256"],files=digest(dest.parent/"adapter-manifest.json")))
        if dest.exists():
            files=list(dest.iterdir())
            require(all(f.is_file() and not f.is_symlink() and f.name in manifest and
                        digest(f)==manifest[f.name]["sha256"] for f in files),"Unexpected adapter files")
            for f in files:
                f.unlink()
            dest.rmdir()
        freeze(TRIAL/"retired.json",read(intent))
    freeze(RUN/"complete.json",dict(winner=d["winner"],decision=digest(RUN/"decision.json"),
            new_evaluations=1500,alpha_reused=1500,deploy=False))
    status("completed",winner=d["winner"],summary=d["summary"])


def acquire(lock):
    started=time.monotonic()
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            elapsed=int(time.monotonic()-started)
            status("queued_for_gpu2",verified_questions=200,controls=100,errors=100,
                   waiting_seconds=elapsed,lock=str(lock.name),gpu=2)
            require(elapsed<36*3600,"GPU 2 lock not released in 36 hours")
            time.sleep(30)
    os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
    status("gpu2_acquired",questions=200,gpu=2)
    cuda_idle([2])


def run():
    require(FOLLOWUP_MODE=="process_grpo" and RUN==ROOT/"runs/alpha-grpo-v3-200" and
            CFG["gpu_indices"]==[2] and len(CFG["gpu_uuids"])==1 and
            CFG["max_new_tokens"]==CONFIG["max_new"],"Wrong GPU or experiment")
    verify_docker_gpu()
    owned_path(ROOT,RUN)
    alpha=initial_parent()
    exp=freeze(RUN/"experiment.json",experiment(alpha))
    for name in ("ktl_train.py","policy1500"):
        link_frozen(RUN/"provenance"/name,BASE/"provenance"/name)
    if (RUN/"decision.json").exists():
        return finish()
    binding(alpha)
    status("verifying_training_batch",gpu=2)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        engine=load_engine(Path(tmp),save_episode_files=False)
        engine.backend.data()
        states=prepare(engine,alpha)
        replay_selected(engine,states)
        baseline(alpha)
    print("Ready: 100 controls, 100 verified errors. Waiting for exclusive GPU 2.",flush=True)
    with (BASE/"controller.lock").open("rb") as lock:
        acquire(lock)
        require(exp==experiment(alpha),"Code changed while waiting")
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine.OUT=Path(tmp)
            collect(engine,states,alpha)
        del states,engine
        require(exp==experiment(alpha),"Rollout source changed")
        model=fit(alpha)
        status("evaluation_1500",gpu=2,adapter=model["adapter_sha256"],target=1500)
        proof=bench.validate(TRIAL,model["adapter_sha256"],command)
        require(exp==experiment(alpha),"Evaluation source changed")
        status("paired_v3_scoring",target=1500)
        r=compare(alpha,model,proof)
        accept=r["gate"]["eligible"]
        summary={k:{"correct":[s["alpha"]["ok"],s["candidate"]["ok"]],"n":s["alpha"]["n"],
                  "early":[s["alpha"]["early"],s["candidate"]["early"]],
                  "fixed":s["fixed"],"regressed":s["regressed"],
                  "violations":[s["alpha"]["violation_questions"],s["candidate"]["violation_questions"]]}
                 for k,s in r["table"].items()}
        freeze(RUN/"decision.json",dict(winner="mixed200" if accept else "alpha",
               incumbent=model if accept else alpha,comparison=digest(RUN/"comparison-1500.json"),
               gate=r["gate"],summary=summary,deploy=False))
        finish()


if __name__=="__main__":
    try:
        run()
    except Exception as e:
        if RUN==ROOT/"runs/alpha-grpo-v3-200":
            write(RUN/"last-error.json",dict(updated=utc(),error=str(e),traceback=traceback.format_exc()))
            status("error",message=str(e)[-900:])
        raise
