"""Mine verified train failures by decision family and turn. GPU 2 is shared serially by the two models."""
import argparse
import fcntl
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import closing
from pathlib import Path

import benchmark1500 as bench
from common import CFG, ROOT, RUN, FOLLOWUP_MODE, REVIEW_CYCLE, REVIEW_ROOT, digest, read, utc, write
from error_mining import eligible, ledger, status
from error_turn_run import HP
from feedback100 import PINNED_DRIVER
from machine import verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from sequential_data import initial_parent
from sequential_trials import artifact, serving_parent
from shared import freeze
from train_replay import load_engine
from balanced_mining import PREVIOUS, initialize, warmup, summarize, seed_train_episodes


def prepare_review(db,pool,parent):
    """기존 알파의 학습 이력을 다시 검산한다. 부족한 경우에만 새 GPU 추론을 요청한다."""
    from adaptive_review import REFERENCE,prior
    from balanced_select import catchup
    from balanced_quota import choose,counts
    from error_correction import SYSTEM
    prior(SYSTEM,parent,bench.CASE_SHA)
    seed_train_episodes(db,pool,parent)
    link_frozen(RUN/"train-wording.json.xz",REFERENCE/"train-wording.json.xz")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        engine=load_engine(Path(tmp),save_episode_files=False)
        engine.backend.data()
        if engine.backend.SPLIT!="train":
            raise ValueError("Require training MCP")
        catchup(engine,db,pool,parent)
    panel=choose(db,pool)
    if len(panel)==100:
        write(RUN/"ready-for-oss.json",{"distribution":counts(panel),"source":"reverified_alpha_train"})
        summarize(db,"ready_for_oss",balanced=100)


def run():
    if FOLLOWUP_MODE=="balanced" and (RUN/"complete.json").is_file():
        return
    if FOLLOWUP_MODE!="adaptive" or RUN!=REVIEW_ROOT/f"cycle-{REVIEW_CYCLE:02d}":
        raise RuntimeError("The historical balanced run is read-only. Start with --adaptive.")
    verify_docker_gpu()
    RUN.mkdir(exist_ok=True,parents=True)
    with (BASE/"controller.lock").open("rb") as lock, closing(ledger()) as db:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        db.execute("PRAGMA busy_timeout=120000")
        os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        if (RUN/"next_feedback.json").exists():
            return
        for name in ("ktl_train.py","policy1500"):
            link_frozen(RUN/"provenance"/name,BASE/"provenance"/name)
        parent=initial_parent()
        if digest(RUN/"provenance/ktl_train.py")!=PINNED_DRIVER or digest(artifact(parent))!=parent["adapter_sha256"]:
            raise ValueError("Unverified alpha or training code")
        previous=read(PREVIOUS/"comparison-1500.json")
        if previous["baseline"]!=parent or previous["cases_sha256"]!=bench.CASE_SHA or previous["training"]!=HP:
            raise ValueError("Parent, task or hyperparameter mismatch")
        status("checking_inputs")
        pool=eligible()
        initialize(db,pool,parent)
        if not (RUN/"cohort/audit.json").exists() and not (RUN/"ready-for-oss.json").exists():
            prepare_review(db,pool,parent)
        from adaptive_review import previous_run,VERSION
        freeze(RUN/"experiment.json",{"parent":parent,"previous":read(previous_run()/"comparison-1500.json")["candidate"],
            "review_protocol":VERSION,"cycle":REVIEW_CYCLE,
            "training":HP,"objective":"chosen","teacher":CFG["teacher_model"],"gpu":2,"seed":42,
            "cases_sha256":bench.CASE_SHA,"cases":1500,"depth":"1-based first incorrect public decision",
            "max_new_tokens":CFG["max_new_tokens"],"one_turn_per_uid":True})
        while not (RUN/"cohort/audit.json").exists():
            if not (RUN/"ready-for-oss.json").exists():
                summarize(db,"loading_alpha")
                with serving_parent(parent,1,80),tempfile.TemporaryDirectory(dir=RUN) as tmp:
                    engine=load_engine(Path(tmp),save_episode_files=False)
                    engine.A.port=bench.PORT
                    engine.backend.data()
                    if engine.A.response_cache or engine.backend.SPLIT!="train":
                        raise ValueError("Unexpected replay settings")
                    warmup(engine,db,pool,parent)
                    from balanced_select import collect
                    collect(engine,db,pool,parent)
            from balanced_teacher import correct
            if correct(db,pool,parent):
                break
        from balanced_teacher import finish
        finish(db,parent,HP)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",action="store_true",required=True)
    ap.parse_args()
    # 새 프로세스마다 RUN과 모델 캐시 경로를 한 번만 계산한다. 성공한 주기는 다시 학습하지 않는다.
    if FOLLOWUP_MODE=="adaptive" and "KTL_REVIEW_CYCLE" not in os.environ:
        count=int(os.environ.get("KTL_REVIEW_COUNT","1"))
        if count<1:
            raise ValueError("Positive cycle count required")
        for i in range(1,count+1):
            subprocess.run([sys.executable,"-B","-u",__file__,"--run"],
                           env=dict(os.environ,KTL_REVIEW_CYCLE=str(i)),check=True)
        sys.exit(0)
    try:
        run()
    except Exception as exc:
        write(RUN/"last-error.json",{"time":utc(),"error":str(exc),"traceback":traceback.format_exc()})
        raise
