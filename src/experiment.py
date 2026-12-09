# 후보별 학습과 결과표 작성은 현행 제어기와 공유한다. 이 파일의 run은 이전 파라미터 탐색 절차를 보존한다.
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from common import CFG, ROOT, RUN, atomic_text, data_digest, digest, params_file, read, round_dir, trial_dir, utc, write
from benchmark1500 import pin_benchmark, validate
from data import DATA, build_driver, make_view, prepare_data
from machine import cuda_idle, environment
from propose import propose_round
from retention import check_trial, finalize, owned_path, release_caches, release_view, retire_completed, seal_adapter


# 작업 경로와 로그를 준비하고 자식 프로세스를 띄운다. 자식도 실행 잠금을 상속해 제어기 중복 실행을 막는다.
def command(args, cwd, env, log):
    cwd.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as out:
        out.write(f"\n{utc()} {json.dumps(args)}\n")
        out.flush()
        return subprocess.Popen(args, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, pass_fds=(int(os.environ["SEARCH_LOCK_FD"]),))


# 후보 소유권을 확인한 뒤 저장된 완료 학습을 재사용하거나 새 어댑터를 학습한다. 종료 시 문항 수, 학습률, 에포크, 유효 배치를 대조한다.
def training(folder, path, entry, driver):
    hp = params_file(path / "parameters.py")
    fit = owned_path(RUN, path / "fit")
    signature = {"experiment":read(RUN/"identity.json")["id"],"round":folder.name, "slot":entry["slot"],
                 "parameters_sha256":data_digest(hp)}
    stamp = fit / "ownership.json"
    if (fit.exists() and not stamp.exists()) or (stamp.exists() and read(stamp) != signature):
        raise ValueError("Trial directory ownership mismatch")
    write(stamp, signature)
    state_path = fit / "status.json"
    saved = state_path.is_file() and read(state_path).get("stage") == "completed"
    # 이미 완료된 두 GPU 학습의 기록을 유지한다. 새 학습에서는 현재 배정된 GPU 수에 맞춰 실행한다.
    workers = len(CFG["gpu_uuids"])
    if workers not in (1, 2):
        raise ValueError("Unsupported training world size")
    if not saved:
        if shutil.disk_usage(RUN).free < 12 * 1024**3:
            raise RuntimeError("Insufficient space for an independent adapter")
        view = make_view(hp["train_examples"])
        env = environment(CFG["gpu_uuids"], "train")
        env.update(KTL_TRIAL_PARAMETERS=str(path / "parameters.py"), KTL_DATA_ROOT=str(view))
        argv = [CFG["train_python"]]
        # 한 장에서 직접 실행하거나 여러 장에서 분산 실행한다. 그래디언트 누적 횟수로 유효 배치 8을 맞춘다.
        if workers > 1:
            argv += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={workers}"]
        argv += [str(driver), "--out", str(fit), "--epochs", str(hp["epochs"]), "--grad-accum", str(8 // workers)]
        cuda_idle(CFG["gpu_indices"])
        proc = command(argv, ROOT / "runtime/train/work", env, fit / "train.log")
        if proc.wait():
            raise RuntimeError(f"Training failed at {path}; see fit/train.log")
    state = read(state_path)
    config = read(fit / "run_config.json")
    actual = config["training_arguments"]
    world = config["world_size"]
    data = config["data"]["splits"]
    # 기대 업데이트 수는 에포크마다 올림한 학습 문항 수 ÷ 유효 배치다. 실제 세계 크기와 누적 횟수도 함께 대조한다.
    if (state["stage"] != "completed" or state["step"] != math.ceil(hp["train_examples"]/8)*hp["epochs"]
        or actual["num_train_epochs"] != hp["epochs"] or actual["learning_rate"] != hp["learning_rate"]
        or data["train"]["n"] != hp["train_examples"] or data["val"]["n"] != CFG["training_monitor_cases"]
        or actual["save_strategy"] != "no" or world not in (1,2) or (not saved and world != workers)
        or world * actual["per_device_train_batch_size"] * actual["gradient_accumulation_steps"] != 8
        or not config["fresh_base"]):
        raise ValueError("Measured training configuration differs from the proposed edit")
    weights = fit / "adapter-manifest.json"
    if not weights.exists():
        write(weights, seal_adapter(owned_path(RUN, fit / "final_adapter")))
    return state, read(weights)["adapter_model.safetensors"]["sha256"]




# 후보별 전체 점수와 세 평가 그룹의 성공 수를 CSV로, 주기별 최고 모델을 JSON으로 기록한다.
def scoreboard(metrics, alphas):
    folder = RUN / "results"
    cols = ["round","slot","train_examples","epochs","learning_rate","correct","n","premature","strict_correct",
            "practical_lookup_correct_of_400","practical_behavior_proxy_correct_of_100","generated_correct_of_1000",
            "format_error","capped","train_loss","train_seconds","optimizer_steps","adapter_sha256","metric_protocol"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for m in sorted(metrics, key=lambda v:(v["round"],v["slot"])):
        group_columns={f"{k}_correct_of_{v['n']}":v["correct"] for k,v in m["by_group"].items()}
        writer.writerow({**m, **m["parameters"], **group_columns})
    atomic_text(folder / "scores.csv", buf.getvalue())
    write(folder / "alphas.json", alphas)


# 초기 파라미터 탐색용 실행 루프다. 원천과 환경을 고정하고 후보를 독립 학습·평가해 주기별 최고 설정을 다음 기준으로 넘긴다.
def run(anchor, status):
    identity = RUN / "identity.json"
    if not identity.exists():
        write(identity, {"id":str(uuid.uuid4()),"created_utc":utc()})
    status("verifying_data")
    manifest = prepare_data()
    benchmark = pin_benchmark()
    snapshot = subprocess.check_output([sys.executable, "-B", str(ROOT/"ops/records.py")], text=True)
    write(RUN / "provenance/replay.json", json.loads(snapshot))
    driver = build_driver()
    files = sorted((ROOT / "src").glob("*.py")) + [ROOT/"config/experiment.json",ROOT/"config/parameters.py",driver]
    source = {str(f.relative_to(ROOT)):digest(f) for f in files}
    provenance = RUN / "provenance/inputs.json"
    info = {"scripts":source,"base":CFG["base_model"],"base_config_sha256":digest(Path(CFG["base_model"])/"config.json"),
            "base_weights_index_sha256":digest(Path(CFG["base_model"])/"model.safetensors.index.json"),
            "teacher_config_sha256":digest(Path(CFG["teacher_model"])/"config.json"),"data":manifest,
            "validation":benchmark}
    if provenance.exists() and read(provenance) != info:
        prior = read(provenance)
        observed = any(RUN.glob("round-*/trials/*/fit/progress.jsonl")) or any(RUN.glob("round-*/trials/*/fit/final_adapter"))
        migration_path = provenance.parent / "retention-upgrade.json"
        migration = read(migration_path) if migration_path.is_file() else {}
        changed = {k for k in set(prior["scripts"])|set(source) if prior["scripts"].get(k)!=source.get(k)}
        retention_only = (changed <= {"src/experiment.py","src/retention.py"} and
                          migration.get("old_scripts") == data_digest(prior["scripts"]) and
                          migration.get("new_scripts") == data_digest(source))
        if (observed and not retention_only) or {k:v for k,v in prior.items() if k!="scripts"} != {k:v for k,v in info.items() if k!="scripts"}:
            raise ValueError("Frozen experiment sources changed after initialization")
        write(provenance.parent / "initialization" / (data_digest(prior) + ".json"), prior)
    write(provenance, info)
    history, alphas = [], []
    if not (RUN / "results/scores.csv").exists():
        scoreboard(history, alphas)
    # 이 루프는 과거 파라미터 전용 비교에 쓰인다. 현재 세 주기의 진입점은 refinement/cycle.py다.
    for number in range(1, CFG["rounds"] + 1):
        folder = round_dir(number)
        status("proposing", round=number, completed=len(history))
        entries = propose_round(folder, anchor, history)
        # The proposals are frozen together. Short jobs start first, independently of the scores.
        schedule = sorted(entries, key=lambda e:(e["parameters"]["train_examples"]*e["parameters"]["epochs"],e["slot"]))
        write(folder / "schedule.json", [e["slot"] for e in schedule])
        completed = []
        for e in schedule:
            slot = e["slot"]
            path = trial_dir(folder, slot)
            metrics_path = path / "metrics.json"
            if metrics_path.exists():
                m = read(metrics_path)
                check_trial(m)
                if (m["parameters"] != e["parameters"] or m["round"] != number or m["slot"] != slot
                    or m["adapter_sha256"] != read(path / "fit/adapter-manifest.json")["adapter_model.safetensors"]["sha256"]):
                    raise RuntimeError("Saved metric belongs to a different trial")
            else:
                status("training", round=number, slot=slot, parameters=e["parameters"], completed=len(history)+len(completed))
                state, weight_sha = training(folder, path, e, driver)
                status("validating", round=number, slot=slot, parameters=e["parameters"], completed=len(history)+len(completed))
                summary = validate(path, weight_sha, command)
                m = {**summary,"round":number,"slot":slot,"parameters":e["parameters"],
                     "train_loss":state["train_metrics"]["train_loss"],
                     "train_seconds":state["train_metrics"]["train_runtime"],"optimizer_steps":state["step"],
                     "adapter_sha256":weight_sha,"completed_utc":utc()}
                check_trial(m)
                write(metrics_path, m)
            completed.append(m)
            scoreboard(history + completed, alphas)
            retire_completed(RUN, folder)
            release_view(RUN, e["parameters"]["train_examples"])
        status("promoting_alpha", round=number, completed=len(history)+len(completed))
        winner = finalize(RUN, folder, completed)
        alphas.append({"round":number,"adapter":str(folder / "alpha/adapter"),"result":winner})
        history.extend(sorted(completed, key=lambda m:m["slot"]))
        anchor = winner["parameters"]
        scoreboard(history, alphas)
    release_caches(ROOT, RUN)
    status("completed", completed=len(history), rounds=len(alphas),
           alpha_models=[a["adapter"] for a in alphas], results=str(RUN / "results/scores.csv"))
