# 이전 파라미터 탐색의 실행 진입점이다. 현행 파라미터 5개·CoT 3개 실험은 refinement/cycle.py가 지휘한다.
import argparse
import fcntl
import os
import sys
import traceback

from common import CFG, ROOT, RUN, params_file, read, round_dir, utc, write
from propose import propose_round


# 기존 제어기의 단계와 현재 후보를 상태 파일에 기록한다.
def status(stage, **detail):
    write(RUN / "status.json", {"stage":stage, "utc":utc(), "pid":os.getpid(), **detail})


# 실험 잠금과 기준 설정을 준비해 기존 탐색을 시작하고 예외가 발생하면 실패 상태를 남긴다.
def main():
    parser = argparse.ArgumentParser(description="Adaptive KTL QLoRA hyperparameter experiment")
    parser.add_argument("--propose-only", action="store_true", help="Prepare or verify round one without training")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("A controller already owns this experiment")
        os.environ["SEARCH_LOCK_FD"] = str(lock.fileno())
        try:
            config_path = RUN / "settings.json"
            anchor = params_file(ROOT / "config" / "parameters.py")
            frozen = {"experiment":CFG, "initial_anchor":anchor}
            if config_path.exists() and read(config_path) != frozen:
                raise RuntimeError("Configuration changed for an existing run")
            write(config_path, frozen)
            if args.propose_only:
                status("proposing", round=1)
                propose_round(round_dir(1), anchor, [])
                status("round_one_proposed", round=1)
                return
            from experiment import run
            run(anchor, status)
        except BaseException as exc:
            status("failed", error=repr(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
