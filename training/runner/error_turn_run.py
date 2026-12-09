"""Resume one GPU-2 run without changing the original alpha or the fixed evaluation."""
import argparse
import fcntl
import os
import traceback
from pathlib import Path

import benchmark1500 as bench
from common import CFG, ROOT, RUN, digest, read, utc, write
from feedback100 import PINNED_DRIVER
from machine import verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from sequential_data import initial_parent
from shared import SOURCE, freeze
from error_mining import eligible, mine, status

HP = {"learning_rate": 2e-6, "train_examples": 100, "epochs": 1}


def run():
    if RUN != ROOT/"runs/alpha-error-turn-100":
        raise RuntimeError("Use the --error-turn container")
    verify_docker_gpu()
    with (BASE/"controller.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ["SEARCH_LOCK_FD"] = str(lock.fileno())
        if (RUN/"complete.json").is_file():
            return
        for name in ("ktl_train.py", "policy1500"):
            link_frozen(RUN/"provenance"/name, BASE/"provenance"/name)
        if digest(RUN/"provenance/ktl_train.py") != PINNED_DRIVER:
            raise ValueError("Frozen training driver changed")
        parent = initial_parent()
        if read(ROOT/"runs/feedback-sequential-01/history.json")["retained_alpha"] != parent:
            raise ValueError("The retained alpha is no longer the registered parent")
        model = Path(parent["adapter"])/"adapter_model.safetensors"
        if digest(model) != parent["adapter_sha256"]:
            raise ValueError("Parent adapter changed")
        status("checking_train_split")
        pool = eligible()
        freeze(RUN/"experiment.json", {
            "parent":parent, "train_source":str(SOURCE), "hp":HP, "method":"chosen",
            "label":"one corrected public decision per unique failed training question",
            "seed":42, "teacher":CFG["teacher_model"], "gpu":[2], "evaluation":bench.CASE_SHA,
            "max_new_tokens":CFG["max_new_tokens"], "evaluation_count":1500, "external_count":0})
        # 성공 사례와 평가 문항을 보충용으로 사용하지 않는다. 탈락하면 미실행 학습 문항에서 더 찾는다.
        while not (RUN/"cohort/audit.json").exists():
            more = mine(parent, pool)
            from error_correction import build
            if build(pool, parent):
                break
            if not more:
                raise RuntimeError("Insufficient verified train failures. Fitting was not started.")
        from error_correction import train_compare
        train_compare(parent, HP)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", required=True)
    ap.parse_args()
    try:
        run()
    except Exception as ex:
        write(RUN/"last-error.json", {"time":utc(), "message":str(ex), "traceback":traceback.format_exc()})
        raise
