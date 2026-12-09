# Docker 진입점. 다섯 설정의 학습·검증을 재개하고 대조군 한 개와 설명 세 조건을 비교한다.
"""Docker controller for one-factor search and four matched curriculum conditions."""
import argparse
import fcntl
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

from shared import (CFG, DESIGN, FIRST, HOME, PROJECT, RUN, data_digest, dataset, digest, freeze,
                    logdir, owned_path, read, utc, version_name, workspace, write)
import data
import experiment
from common import atomic_text, params_file, params_text, round_dir, trial_dir
from propose import propose_round
from retention import check_trial, seal_adapter
from machine import verify_docker_gpu


# 단계, 주기, 후보를 status.json에 기록한다. PID 네임스페이스를 함께 저장해 호스트에서도 컨테이너 속 프로세스를 구별한다.
def status(stage, **fields):
    write(RUN / "status.json", {"stage":stage, "utc":utc(), "pid":os.getpid(),
          "pid_namespace":os.readlink("/proc/self/ns/pid"),"container":os.environ.get("KTL_RUN_CONTAINER"),**fields})


# 점수 기록의 주기와 후보 번호로 해당 학습 결과의 final_adapter 위치를 찾는다.
def model_path(row):
    return owned_path(RUN, trial_dir(round_dir(row["round"]),row["slot"]) / "fit/final_adapter")


# 근거 확보에 성공한 문항 수, 조기 종료 수, 엄격한 성공 수 순으로 비교할 정렬 키를 만든다.
def metrics_of(row):
    return (-row["correct"], row["premature"], -row["strict_correct"])


# 후보 번호와 가중치 SHA-256을 한 쌍으로 남겨 이후 승격과 삭제에서 같은 모델을 가리킨다.
def ref(row):
    return {"round":row["round"], "slot":row["slot"], "sha256":row["adapter_sha256"]}


# 어댑터 파일을 다시 해시해 점수에 기록된 모델과 일치하는지 확인한 뒤 경로를 반환한다.
def verified_model(row):
    path = model_path(row)
    manifest = read(path.parent / "adapter-manifest.json")
    if manifest["adapter_model.safetensors"]["sha256"] != row["adapter_sha256"] or seal_adapter(path) != manifest:
        raise ValueError("Unverified selected adapter")
    return path


# 탈락 모델의 소유권과 해시를 확인하고 임시 이름으로 옮겨 가중치를 제거한다. 중단 후에도 기록을 따라 정리를 마칠 수 있다.
def retire_model(loser, winner):
    # 동일한 가중치를 승자와 탈락자로 동시에 처리하는 상황을 차단한다.
    if ref(loser) == ref(winner):
        return
    path = model_path(loser)
    fit = path.parent
    manifest = read(fit / "adapter-manifest.json")
    if manifest["adapter_model.safetensors"]["sha256"] != loser["adapter_sha256"]:
        raise ValueError("Wrong model manifest")
    legacy = fit / "removal.json"
    tomb = fit / ".retiring-curriculum"
    if legacy.is_file():
        if read(legacy)["weights_sha256"] != loser["adapter_sha256"] or path.exists() or tomb.exists():
            raise ValueError("Invalid previous retirement")
        return
    journal = fit / "curriculum-retirement.json"
    if path.exists():
        verified_model(loser)
        if tomb.exists():
            raise ValueError("Two copies of a retiring adapter")
        freeze(journal, {"loser":ref(loser),"winner":ref(winner),"manifest":data_digest(manifest)})
        path.rename(tomb)
    receipt = read(journal)
    if receipt["loser"] != ref(loser) or receipt["manifest"] != data_digest(manifest):
        raise ValueError("Retirement journal mismatch")
    if tomb.exists():
        for f in tomb.iterdir():
            if f.name not in manifest or f.is_symlink() or not f.is_file():
                raise ValueError("Unexpected file in retiring model")
            f.unlink()
        tomb.rmdir()
    write(legacy, {"weights_sha256":loser["adapter_sha256"],"winner":receipt["winner"],
                   "bytes":sum(x["size"] for x in manifest.values()),"utc":utc()})


# 두 후보의 점수로 승자를 정하고 탈락 모델을 정리한다. 세 지표가 모두 같으면 먼저 보유하던 후보가 남는다.
def battle(file, incumbent, challenger):
    if incumbent.get("metric_protocol")!=challenger.get("metric_protocol"):
        raise ValueError("Parameter comparison needs scores from the same parser")
    winner,loser = ((challenger,incumbent) if metrics_of(challenger)<metrics_of(incumbent)
                    else (incumbent,challenger))
    receipt = {"incumbent":ref(incumbent),"challenger":ref(challenger),"winner":ref(winner)}
    if file.exists() and read(file).get("applied"):
        if read(file) != {**receipt,"applied":True}:
            raise ValueError("Existing promotion changed")
        return winner
    # 정리 전에 승자를 검증한다. 적용 완료 여부는 삭제와 승격을 다시 실행할 때 사용한다.
    verified_model(winner)
    freeze(file,{**receipt,"applied":False})
    retire_model(loser,winner)
    write(file,{**receipt,"applied":True})
    return winner


# 원본 또는 개선 버전의 데이터 경로를 선택한다. 문항 추출 순서는 원본과 같은 파일을 참조한다.
def configure_data(version):
    source=dataset(version)
    data.SOURCE=source
    data.DATA = RUN/"data" if version==FIRST else source/"views"
    if version!=FIRST:
        data.DATA.mkdir(exist_ok=True)
        order=data.DATA/"train-order.json"
        if not order.exists():
            os.link(source/"data/train-order.json" if (source/"data/train-order.json").is_file() else RUN/"data/train-order.json",order)
        expected=source/"data/train-order.json" if (source/"data/train-order.json").is_file() else RUN/"data/train-order.json"
        if not order.samefile(expected):
            raise ValueError("Sample order changed")


# 후보 설정과 데이터 버전을 고정하고 학습·평가를 실행한다. 이미 저장된 점수는 설정과 어댑터 해시가 맞아야 재사용한다.
def fit(cycle, slot, hp, version):
    if slot in (31,32,33):
        import cot_quota
        if cot_quota.active(cycle):
            audit=read(cot_quota.revision(cycle)/(version+"-audit.json"))
            if (cot_quota.excluded(cycle,slot) or audit.get("quota_protocol")!=cot_quota.PROTOCOL
                    or audit.get("actual_changed")!=100 or audit.get("changed_in_fit")!=100):
                raise ValueError("Training requires exactly 100 verified changes in the actual fitted sample")
            import reviewed_cot
            if reviewed_cot.active(cycle):
                reviewed_cot.require_training_audit(audit)
    rnd=round_dir(cycle)
    trial=trial_dir(rnd,slot)
    result=trial/"metrics.json"
    if result.exists():
        m=read(result)
        check_trial(m)
        if ((m["round"],m["slot"],m["parameters"],m.get("dataset_version",FIRST))!=(cycle,slot,hp,version)
                or m["adapter_sha256"]!=read(trial/"fit/adapter-manifest.json")["adapter_model.safetensors"]["sha256"]):
            raise ValueError("Cannot reuse a mismatched result")
        return {**m,"dataset_version":version}
    configure_data(version)
    if not (trial/"parameters.py").exists():
        atomic_text(trial/"parameters.py",params_text(hp))
    if params_file(trial/"parameters.py")!=hp:
        raise ValueError("Changed settings for a paired experiment")
    # 데이터 버전과 원본 해시를 후보에 묶어 같은 번호로 다른 학습셋이 섞이는 것을 막는다.
    freeze(trial/"curriculum-input.json",{"version":version,"parameters":hp,
           "source_sha256":read(data.SOURCE/"data/READY.json")["splits"]["train"]["source_sha256"]})
    status("training",round=cycle,slot=slot,dataset_version=version)
    state,sha=experiment.training(rnd,trial,{"slot":slot},RUN/"provenance/ktl_train.py")
    status("validating",round=cycle,slot=slot,dataset_version=version)
    m=experiment.validate(trial,sha,experiment.command)
    m.update(round=cycle,slot=slot,parameters=hp,dataset_version=version,adapter_sha256=sha,
             train_loss=state["train_metrics"]["train_loss"],train_seconds=state["train_metrics"]["train_runtime"],
             optimizer_steps=state["step"],completed_utc=utc())
    check_trial(m)
    write(result,m)
    from rollout_review import archive_completed
    # 정확도 집계가 끝난 후보의 실행 이력을 별도로 진단한다.
    archive_completed(strict=False)
    if version==FIRST:
        from retention import release_view
        release_view(RUN,hp["train_examples"])
    return m


# 실험이 생성한 버전의 소유권을 검증하고 데이터 파일을 정리한다. 재현에 쓰는 생성 기록은 별도로 관리한다.
def retire_data(version):
    if version==FIRST:
        return
    target=dataset(version)
    record=HOME/"receipts"/(version+"-data.json")
    if record.exists() and read(record).get("removed") and not target.exists():
        return
    tomb=owned_path(RUN,target.with_name("."+version+"-retiring"))
    if target.exists():
        ownership=read(target/"owner.json")
        if ownership!={"run":read(RUN/"identity.json")["id"],"version":version}:
            raise ValueError("Dataset ownership mismatch")
        if {f.name for f in target.iterdir()}-{"owner.json","delivery","data","views"} or tomb.exists():
            raise ValueError("Unexpected dataset contents")
        ready=read(target/"data/READY.json")
        r={"version":version,"source_sha256":ready["splits"]["train"]["source_sha256"],
           "tokens_sha256":ready["splits"]["train"]["tokens_sha256"],"n":ready["splits"]["train"]["n"]}
        freeze(record,{**r,"removed":False})
        target.rename(tomb)
    r=read(record)
    if tomb.exists():
        if tomb.is_symlink() or not shutil.rmtree.avoids_symlink_attacks:
            raise ValueError("Unsafe data retirement")
        shutil.rmtree(tomb)
    write(record,{**r,"removed":True})


# 다음 주기의 OSS 제안과 결과표에 전달할 설정, 데이터 버전, 점수를 추린다.
def history_entry(m):
    return {k:m[k] for k in ("round","slot","parameters","dataset_version","correct","n",
                              "premature","strict_correct","by_group")}


# 후보별 점수표와 주기별 승자 목록을 현재까지 확정된 결과로 갱신한다.
def publish(rows,alphas):
    experiment.scoreboard(rows,alphas)
    write(HOME/"results.json",{"planned":27,"completed":len(rows),
          "trials":[history_entry(m) for m in rows],"alphas":[ref(a["result"]) for a in alphas]})


# 같은 기준값에서 한 항목씩 바꾼 파라미터 후보 5개를 학습·평가하고 최고 후보를 반환한다.
def search_cycle(cycle, parent, hp, history, alphas):
    folder=round_dir(cycle)
    status("proposing",round=cycle,dataset_version=parent)
    # 첫 주기는 이미 제안된 후보 번호 05·09·10·07·01을 사용한다. 다음 주기부터 누적 성적을 OSS에 전달한다.
    if cycle==1:
        entries=[read(trial_dir(folder,s)/"proposal.json") for s in DESIGN["first_slots"]]
    else:
        entries=propose_round(folder,hp,[history_entry(m) for m in history])
    if len(entries)!=5 or len({data_digest(e["parameters"]) for e in entries})!=5:
        raise ValueError("Expected five distinct proposals")
    # 모든 후보는 공통 기준과 한 항목만 달라야 하며 후보 전체가 세 파라미터를 모두 다뤄야 한다.
    for e in entries:
        changed=[k for k in hp if hp[k]!=e["parameters"][k]]
        if changed!=[e["field"]] or e["tool_call"]["field"]!=changed[0]:
            raise ValueError("Proposal changed more than one parameter")
    if {e["field"] for e in entries}!=set(hp):
        raise ValueError("Missing search axis")
    # 다섯 설정을 먼저 기록한 후 학습한다. 앞 후보의 점수로 같은 주기의 다음 설정을 바꾸지 않는다.
    freeze(logdir(cycle)/"parameters.json",{"anchor":hp,"dataset":parent,
           "slots":[e["slot"] for e in entries],"proposals":[e["tool_call"] for e in entries]})
    best=None
    for e in entries:
        m=fit(cycle,e["slot"],e["parameters"],parent)
        history.append(m)
        publish(history,alphas)
        best=m if best is None else battle(logdir(cycle)/f"parameter-{e['slot']:02d}.json",best,m)
    return best


# 파라미터 탐색은 기존 기록을 잇고 데이터 비교는 대조군을 포함한 새 프로토콜에서 수행한다.
def main_loop():
    from selection import run
    run()


def controller_lock(path, role):
    inherited=os.environ.pop("KTL_TRANSITION_"+role+"_FD", None)
    if inherited is None:
        return path.open("a")
    descriptor=int(inherited)
    if not os.path.samestat(os.fstat(descriptor), path.stat()):
        raise ValueError("Inherited descriptor is not this run's lock")
    os.set_inheritable(descriptor, False)
    return os.fdopen(descriptor,"a")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    # 시작 전에 실제로 보이는 GPU의 UUID가 Docker에 배정한 장치와 같은지 검사한다.
    verify_docker_gpu()
    HOME.mkdir(parents=True,exist_ok=True)
    with controller_lock(HOME/"supervisor.lock","SUPERVISOR") as supervisor, controller_lock(RUN/"controller.lock","CONTROLLER") as lock:
        fcntl.flock(supervisor,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(HOME/"supervisor.json",{"pid":os.getpid(),"started_utc":utc()})
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        try:
            main_loop()
        except BaseException as exc:
            status("failed",error=repr(exc))
            traceback.print_exc()
            raise
