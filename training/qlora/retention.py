# 점수를 매긴 가중치의 소유권과 해시를 확인하고, 최고 모델을 남기는 과정과 삭제 내역을 재개 가능한 기록으로 보존한다.
"""Promote a verified per-round champion before pruning this round's trial files."""
import math
import re
import shutil
from pathlib import Path

from common import CFG, data_digest, digest, read, trial_dir, utc, write


# 결과 루트 밖의 경로와 중간 심볼릭 링크를 거부해 다른 실험의 파일에 작업하지 않도록 한다.
def owned_path(root, path):
    if not path.is_absolute() or path == root or not path.is_relative_to(root):
        raise ValueError("Path outside this search")
    cur = root
    if root.is_symlink() or root.resolve(strict=True) != root:
        raise ValueError("Run root is redirected")
    for part in path.relative_to(root).parts:
        if part in (".", ".."):
            raise ValueError("Unexpected path component")
        cur /= part
        if cur.is_symlink():
            raise ValueError(f"Refusing redirected output: {cur}")
    return path


# 어댑터 필수 파일과 기본 모델·LoRA 설정을 검증하고 파일별 크기와 SHA-256 목록을 돌려준다.
def seal_adapter(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Missing regular adapter directory")
    accepted = {"README.md","adapter_config.json","adapter_model.safetensors","chat_template.jinja",
                "tokenizer.json","tokenizer_config.json","special_tokens_map.json","training_args.bin",
                "added_tokens.json","generation_config.json","vocab.json","merges.txt"}
    files = sorted(path.iterdir())
    if not {"adapter_model.safetensors", "adapter_config.json"} <= {v.name for v in files}:
        raise ValueError("Incomplete adapter")
    if any(p.name not in accepted or p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Unexpected file in adapter output")
    config = read(path / "adapter_config.json")
    if (config.get("base_model_name_or_path") != CFG["base_model"] or config.get("r") != 16
            or config.get("lora_alpha") != 32):
        raise ValueError("Unexpected adapter base or LoRA settings")
    return {p.name:{"size":p.stat().st_size,"sha256":digest(p)} for p in files}


# 세 그룹의 분모와 지표 합계를 검사해 일부 문항만 채점된 후보가 승격되지 않게 한다.
def check_trial(metrics):
    from benchmark1500 import CASE_SHA, GROUPS, LEGACY_PROTOCOL, PROTOCOL
    # 검증셋과 같은 프로토콜·분모로 나온 점수만 비교한다.
    groups=metrics.get("by_group",{})
    if (metrics.get("metric_protocol") not in (LEGACY_PROTOCOL,PROTOCOL) or metrics.get("cases_sha256")!=CASE_SHA
            or metrics["n"]!=CFG["validation_cases"] or {k:g["n"] for k,g in groups.items()}!=GROUPS
            or any(metrics[k]!=sum(g[k] for g in groups.values()) for k in ("n","correct","premature","strict_correct","format_error","capped"))
            or any(not 0<=g[k]<=g["n"] for g in groups.values() for k in ("correct","premature","format_error","capped"))
            or any(not 0<=g["strict_correct"]<=g["correct"] for g in groups.values())):
        raise ValueError("Invalid validation result")


# 이전 탐색의 승자 비교 순서를 정한다. 정답, 조기 종료, 엄격한 성공이 동률이면 후보 번호가 작은 쪽이 앞선다.
def rank_key(m):
    return -m["correct"],m["premature"],-m["strict_correct"],m["slot"]


# 완료된 독립 파라미터 후보들의 설정·점수를 검산하고 기존 탐색 규칙에 따른 최고 후보를 고른다.
def select(metrics):
    if len(metrics) != CFG["trials_per_round"] or {m["slot"] for m in metrics} != set(range(1, len(metrics)+1)):
        raise ValueError("All ten independent trials must finish before promotion")
    if len({data_digest(m["parameters"]) for m in metrics}) != len(metrics):
        raise ValueError("Duplicate trial settings")
    for m in metrics:
        check_trial(m)
    if len({m["metric_protocol"] for m in metrics})!=1:raise ValueError("Mixed scoring protocols")
    return min(metrics, key=rank_key)


# 각 후보의 소유 기록·설정·가중치 해시를 점수와 연결해 정리할 실제 폴더를 검증한다.
def owners_for(run, folder, metrics):
    if folder.parent != run or not re.fullmatch(r"round-\d{2}", folder.name):
        raise ValueError("Round does not belong to this run")
    owners = {}
    for m in metrics:
        fit = owned_path(run, trial_dir(folder, m["slot"]) / "fit")
        owner = read(fit / "ownership.json")
        if owner != {"experiment":read(run / "identity.json")["id"],"round":folder.name,"slot":m["slot"],
                     "parameters_sha256":data_digest(m["parameters"])}:
            raise ValueError("Training ownership check failed")
        receipt = read(fit / "adapter-manifest.json")
        if m["adapter_sha256"] != receipt["adapter_model.safetensors"]["sha256"]:
            raise ValueError("Validation did not use the adapter selected for retention")
        owners[m["slot"]] = (fit, receipt)
    return owners


# 파일 목록과 지문을 대조한 탈락 어댑터만 제거하고 삭제한 바이트 수와 지문을 남긴다.
def prune_losers(run, metrics, champion, owners):
    freed = {}
    for m in metrics:
        if m["slot"] == champion["slot"]:
            continue
        fit, manifest = owners[m["slot"]]
        src = owned_path(run, fit / "final_adapter")
        retiring = owned_path(run, fit / ".retiring-adapter")
        # 중단된 삭제도 복원할 수 있게 원본, 정리 중 폴더, 삭제 영수증을 구별한다.
        removal = fit / "removal.json"
        if removal.exists():
            result = read(removal)
            if src.exists() or retiring.exists() or result["weights_sha256"] != m["adapter_sha256"]:
                raise ValueError("Previously pruned output failed verification")
            freed[str(m["slot"])] = result["bytes"]
            continue
        journal = fit / "prune-authorized.json"
        if src.exists():
            if retiring.exists() or seal_adapter(src) != manifest:
                raise ValueError("Unrecognized loser adapter")
            write(journal, {"winner":champion["adapter_sha256"],"winner_slot":champion["slot"],
                            "retiring_manifest":data_digest(manifest)})
            src.rename(retiring)
        if not journal.exists() or read(journal)["retiring_manifest"] != data_digest(manifest):
            raise ValueError("Missing or invalid deletion journal")
        if retiring.exists():
            for file in retiring.iterdir():
                if file.name not in manifest or file.is_symlink() or not file.is_file():
                    raise ValueError("Unexpected file in retiring adapter")
                file.unlink()
            retiring.rmdir()
        size = sum(v["size"] for v in manifest.values())
        write(removal, {"utc":utc(),"bytes":size,"winner_slot":read(journal)["winner_slot"],
                        "weights_sha256":m["adapter_sha256"]})
        freed[str(m["slot"])] = size
    return freed


# 평가가 끝난 후보 중 현재 최고를 보존하고 기존 탐색에서 뒤처진 가중치를 순차 정리한다.
def retire_completed(run, folder):
    """A loser under a fixed total ordering cannot become this round's winner later."""
    if (folder / "retention.json").exists():
        return
    metrics = [read(f) for f in sorted((folder / "trials").glob("*/metrics.json"))]
    if not metrics or len(metrics) == CFG["trials_per_round"]:
        return  # finalize handles the last comparison and atomically renames the winner.
    if len({m["slot"] for m in metrics}) != len(metrics) or len({data_digest(m["parameters"]) for m in metrics}) != len(metrics):
        raise ValueError("Duplicate scored trial")
    for m in metrics:
        check_trial(m)
    winner = min(metrics, key=rank_key)
    owners = owners_for(run, folder, metrics)
    fit, manifest = owners[winner["slot"]]
    adapter = owned_path(run, fit / "final_adapter")
    if seal_adapter(adapter) != manifest:
        raise ValueError("Provisional winner failed checksum verification")
    write(folder / "leader.json", {"scored":len(metrics),"winner_slot":winner["slot"],
                                  "sha256":winner["adapter_sha256"],"adapter":str(adapter)})
    prune_losers(run, metrics, winner, owners)


# 기존 탐색 주기의 최고 가중치를 alpha 위치에 보존하고 소유·보관 기록을 완성한다.
def finalize(run, folder, metrics):
    champion = select(metrics)
    owners = owners_for(run, folder, metrics)
    alpha = owned_path(run, folder / "alpha" / "adapter")
    alpha.parent.mkdir(exist_ok=True)
    fit, receipt = owners[champion["slot"]]
    src = owned_path(run, fit / "final_adapter")
    if not alpha.exists():
        if seal_adapter(src) != receipt:
            raise ValueError("Champion checksum mismatch before promotion")
        src.rename(alpha)
    if seal_adapter(alpha) != receipt or src.exists():
        raise ValueError("Champion promotion failed verification")
    write(alpha.parent / "result.json", champion)
    freed = prune_losers(run, metrics, champion, owners)
    write(folder / "leader.json", {"scored":len(metrics),"winner_slot":champion["slot"],
                                  "sha256":champion["adapter_sha256"],"adapter":str(alpha),"final":True})
    write(folder / "retention.json", {"alpha_slot":champion["slot"],"alpha":str(alpha),"removed":freed,
                                      "removed_bytes":sum(freed.values()),"retained_adapter_count":1})
    return champion


# 후보용 데이터 인덱스와 링크를 정리한다. 공유 토큰 원본을 삭제하지 않도록 대상 종류와 경로를 확인한다.
def release_view(run, n):
    """The canonical rows and their frozen order reconstruct this per-size index."""
    if n not in CFG["values"]["train_examples"]:
        raise ValueError("Unknown data view")
    view = owned_path(run, run / "data" / f"n-{n}" / "data")
    if not view.exists():
        return
    source = Path(CFG["source"]) / "data"
    receipt = run / "data" / "released-views" / f"n-{n}.json"
    meta_file = view / "READY.json"
    index_file = view / "train.index.json"
    links = {"train.i32","val.i32","val.index.json"}
    if any(p.name not in links | {"train.index.json","READY.json"} for p in view.iterdir()):
        raise ValueError("Unexpected file in generated data view")
    for name in links:
        link = view / name
        if link.is_symlink() and link.resolve(strict=True) == (source/name).resolve(strict=True):
            continue
        if link.exists() or link.is_symlink():
            raise ValueError("Unexpected data-view reference")
    if meta_file.is_file() and index_file.is_file():
        data = read(owned_path(run, meta_file))
        if digest(owned_path(run,index_file)) != data["splits"]["train"]["index_sha256"]:
            raise ValueError("Data view has changed")
        write(receipt, {"train_count":n,"train_index_sha256":data["splits"]["train"]["index_sha256"],
                        "source_token_sha256":data["splits"]["train"]["tokens_sha256"],
                        "selection":"first N IDs of data/train-order.json","utc":utc()})
    if not receipt.is_file():
        raise ValueError("Missing data view receipt")
    for fname in links:
        (view / fname).unlink(missing_ok=True)  # unlink references only
    for f in (index_file, meta_file):
        owned_path(run,f).unlink(missing_ok=True)
    view.rmdir()
    view.parent.rmdir()


# 기존 파라미터 탐색의 모든 주기가 확정된 뒤 해당 프로젝트가 생성한 역할별 임시 캐시를 정리한다.
def release_caches(project, run):
    """Runs only after all training/evaluation children finish and both alphas are sealed."""
    if run.parent.parent != project or not all((run / f"round-{n:02d}/retention.json").is_file()
                                                for n in range(1, CFG["rounds"]+1)):
        raise ValueError("Cache release requires finalized rounds")
    cache_root = owned_path(project, project / "runtime")
    receipt_path = run / "results/cache-retirement.json"
    report = read(receipt_path) if receipt_path.exists() else {}
    roles = ["teacher","train","policy-export","policy-serve","policy-client",*(f"score-{g}" for g in CFG["gpu_indices"])]
    for role in roles:
        base = owned_path(project, cache_root / role)
        for name in ("triton","cuda","inductor","vllm","config","unsloth","work"):
            d = owned_path(project, base/name)
            if not d.exists():
                continue
            if not d.is_dir():
                raise ValueError("Unexpected cache target")
            # Known project-generated caches only; rmtree on Linux unlinks internal symlinks.
            size = sum(f.lstat().st_size for f in d.rglob("*") if not f.is_symlink() and f.is_file())
            report[f"{role}/{name}"] = {"bytes":size,"utc":utc()}
            write(receipt_path,report)
            shutil.rmtree(d)
