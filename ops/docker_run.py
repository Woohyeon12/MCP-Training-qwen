# KTL 호스트에서 실제 Docker를 시작한다. 허용한 장치는 물리 GPU 2 한 장이며, 모델과 가상환경은 읽기 전용으로 연결한다.
"""Start or resume the experiment in its assigned single-GPU Docker container."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/experiment.json").read_text())
KERNEL_CACHE = Path("/root/swh_works/mcp-methodology-35b-qlora-20261110/cache/inductor")
PRIVATE_KERNEL_CACHE = ROOT / "runtime/train/inductor/legacy-path"


# Docker와 nvidia-smi의 짧은 조회 결과를 읽고 명령 실패를 호출자에게 전달한다.
def output(*argv):
    return subprocess.check_output(argv, text=True).strip()


# 호스트에 존재하는 실경로를 같은 컨테이너 경로에 연결할 마운트 인수를 만든다.
def mount_args(path, readonly=False):
    path = Path(path).resolve(strict=True)
    return ["--mount", f"type=bind,src={path},dst={path}" + (",readonly" if readonly else "")]


# 기존 컴파일 파일이 기억하는 절대 경로에 연결할 사본을 프로젝트 캐시에 준비한다. 예전 프로젝트의 튜닝 기록은 읽기만 한다.
def prepare_kernel_cache():
    # The packaged Torch graphs include the original absolute path in their tuning metadata.
    # A private copy at that path lets the kernels update it without changing the source project.
    if PRIVATE_KERNEL_CACHE.is_dir():
        return
    PRIVATE_KERNEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PRIVATE_KERNEL_CACHE.parent) as tmp:
        copy = Path(tmp) / "cache"
        shutil.copytree(KERNEL_CACHE, copy)
        if not PRIVATE_KERNEL_CACHE.exists():
            copy.rename(PRIVATE_KERNEL_CACHE)


# 지정 이미지·물리 GPU UUID·컨테이너 소유권·캐시 마운트를 검사한다. 같은 컨테이너를 재개하거나 GPU 한 장만 보이는 컨테이너를 띄운다.
def start(three_shot=False,alpha=False,omission=False,lower_rate=False,sequential=False,error_turn=False,
          balanced=False,adaptive=False,cycles=1,recovery=False,process_grpo=False,grpo_chain=False,decision_grpo=False):
    name, image = CONFIG["docker_container"], CONFIG["docker_image"]
    if cycles < 1 or (cycles!=1 and not adaptive):
        raise ValueError("--cycles needs --adaptive and a positive total cycle count")
    if decision_grpo:
        if grpo_chain:
            raise ValueError("Separate campaigns required")
        process_grpo = True
    if grpo_chain:
        process_grpo = True
    if process_grpo:
        name += "-process-grpo-100" + ("-retry-10" if grpo_chain else "")
        if decision_grpo:
            name += "-decision"
        three_shot = True
    elif recovery:
        name += "-recovery-100"
        three_shot = True
    elif adaptive:
        name += f"-adaptive-{cycles}"
        three_shot = True
    elif balanced:
        name += "-balanced"
        three_shot = True
    elif error_turn:
        name += "-error-turn"
        three_shot = True
    elif sequential:
        name += "-sequential"
        three_shot = True
    elif omission or lower_rate:
        name += "-omission-lr" if lower_rate else "-omission"
        three_shot=True
    elif alpha:
        name += "-alpha-3shot"
        three_shot=True
    elif three_shot:
        name += "-3shot"
    indices, uuids = CONFIG["gpu_indices"], CONFIG["gpu_uuids"]
    if len(indices) != 1 or indices != [2] or len(uuids) != 1:
        raise ValueError("This launcher reserves physical GPU 2 only")
    # 호스트 인덱스 2에 할당된 UUID를 확인한다. 컨테이너 안에서는 같은 카드가 논리 0번으로 보일 수 있다.
    uid = uuids[0]
    actual = output("nvidia-smi", "-i", str(indices[0]), "--query-gpu=uuid", "--format=csv,noheader")
    if actual != uid or output("docker", "image", "inspect", image, "--format", "{{.Id}}") != image:
        raise RuntimeError("Assigned GPU or pinned image does not match")
    existing = output("docker", "ps", "-a", "--filter", f"name=^/{name}$", "--format", "{{.Names}}")
    if existing:
        record = json.loads(output("docker", "inspect", name))[0]
        devices = record["HostConfig"]["DeviceRequests"] or []
        if (record["Config"]["Labels"].get("ktl.mcp.project") != str(ROOT) or record["Image"] != image
                or len(devices) != 1 or devices[0].get("DeviceIDs") != [uid]):
            raise RuntimeError("Container name is already in use by another configuration")
        if not any(m["Source"] == str(PRIVATE_KERNEL_CACHE) and m["Destination"] == str(KERNEL_CACHE)
                   and m["RW"] for m in record["Mounts"]):
            raise RuntimeError("The existing container requires the private Inductor cache mount")
        if not record["State"]["Running"]:
            subprocess.run(["docker", "start", name], check=True)
        print(name, flush=True)
        return

    storage = Path("/root/swh_works")
    if not ROOT.is_relative_to(storage) or not (ROOT / "runs/search-01/identity.json").is_file():
        raise RuntimeError("Existing KTL experiment not found")
    args = ["docker", "run", "-d", "--pull", "never", "--name", name, "--init", "--restart", "on-failure:3",
            "--network", "none", "--shm-size", "16g", "--gpus", f"device={uid}", "--workdir", str(ROOT),
            "--label", f"ktl.mcp.project={ROOT}", "--log-opt", "max-size=20m", "--log-opt", "max-file=2",
            "--env", f"KTL_RUN_CONTAINER={name}", "--env", f"KTL_RUN_IMAGE={image}",
            "--env", f"CUDA_VISIBLE_DEVICES={uid}", "--env", "HF_HUB_OFFLINE=1",
            "--env", "TRANSFORMERS_OFFLINE=1", "--env", "PYTHONDONTWRITEBYTECODE=1"]
    # 모델 파일은 공유하고 이 실험의 결과·캐시에만 쓰기 권한을 준다. 네트워크는 컨테이너 내부 루프백을 사용한다.
    args.extend(mount_args(storage, readonly=True))
    args.extend(mount_args("/root/.local/share/uv/python", readonly=True))
    run_mount = ROOT/"runs"/("three-shot-cot-100-alpha" if alpha else "three-shot-cot-100") if three_shot else ROOT/"runs"
    if omission or lower_rate:
        run_mount = ROOT/"runs"/("omission-feedback-lr2e-6" if lower_rate else "omission-feedback-100")
    if sequential:
        run_mount = ROOT/"runs/feedback-sequential-01"
    if error_turn:
        run_mount = ROOT/"runs/alpha-error-turn-100"
    if balanced:
        run_mount = ROOT/"runs/alpha-balanced-turn-100"
    if adaptive:
        run_mount = ROOT/"runs/alpha-adaptive-turn-100"
        args.extend(["--env", f"KTL_REVIEW_COUNT={cycles}"])
    if recovery:
        run_mount = ROOT/"runs/alpha-recovery-turn-100"
    if process_grpo:
        run_mount = ROOT/"runs/alpha-process-grpo-100"
        if grpo_chain:
            run_mount = ROOT/"runs/alpha-grpo-retry-10"
            args.extend(["--env", "KTL_GRPO_CHAIN=1"])
        if decision_grpo:
            # 기존 연속 실험이 해시로 고정한 common.py는 그대로 둔다. 새 컨테이너
            # 안에서만 같은 설정에 별도 결과 경로를 붙여서 모든 하위 프로세스에 적용한다.
            run_mount = ROOT/"runs/alpha-grpo-decision"
            if run_mount.is_symlink():
                raise ValueError("Unexpected run link")
            run_mount.mkdir(exist_ok=True)
            overlay = run_mount/"runtime-common.py"
            data = (ROOT/"src/common.py").read_bytes() + (
                '\nRUN = ROOT / "runs" / "alpha-grpo-decision"\n'
                'CFG["docker_container"] += "-decision"\n'
                'CAMPAIGN = RUN / "feedback-cycles"\nFEEDBACK_AREA = RUN\n').encode()
            if not overlay.exists():
                with overlay.open("xb") as f:
                    f.write(data)
            if overlay.is_symlink() or overlay.read_bytes() != data:
                raise ValueError("Decision runtime configuration changed")
            args.extend(["--mount", f"type=bind,src={overlay},dst={ROOT}/src/common.py,readonly"])
    if three_shot:
        run_mount.mkdir(exist_ok=True)
        args.extend(["--env","KTL_THREE_SHOT_RUN="+("process_grpo" if process_grpo else "recovery" if recovery else "adaptive" if adaptive else "balanced" if balanced else "error_turn" if error_turn else "sequential" if sequential else "omission_lr" if lower_rate else "omission" if omission else "alpha" if alpha else "1"),"--env",
                     "PYTHONPATH="+":".join(map(str,(ROOT/"src",ROOT/"refinement",CONFIG["runtime_support"])))])
    for path in (run_mount, ROOT / "runtime"):
        args.extend(mount_args(path))
    prepare_kernel_cache()
    args.extend(["--mount", f"type=bind,src={PRIVATE_KERNEL_CACHE},dst={KERNEL_CACHE}"])
    interpreter=CONFIG["teacher_python"] if three_shot else "/usr/bin/python3"
    script="ops/three_shot_run.py" if three_shot else "refinement/cycle.py"
    if omission or lower_rate:
        script="ops/omission_run.py"
    if sequential:
        script="ops/sequential_run.py"
    if error_turn:
        script="ops/error_turn_run.py"
    if balanced or adaptive:
        script="ops/balanced_run.py"
    if recovery:
        script="ops/recovery_run.py"
        # A paused cohort is a data condition. Do not repeat an identical failed run.
        args[args.index("on-failure:3")]="on-failure:1"
    if decision_grpo:
        script="ops/decision_run.py"
    elif grpo_chain:
        script="ops/grpo_chain.py"
    elif process_grpo:
        script="ops/grpo_run.py"
        args[args.index("on-failure:3")]="on-failure:1"
    args.extend(["--entrypoint", interpreter, image, "-B", "-u", script, "--run"])
    subprocess.run(args, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true", required=True)
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--three-shot",action="store_true")
    options.add_argument("--alpha",action="store_true")
    options.add_argument("--omission",action="store_true")
    options.add_argument("--lower-rate",action="store_true")
    options.add_argument("--sequential",action="store_true",help="Run the three feedback methods consecutively on physical GPU 2")
    options.add_argument("--error-turn",action="store_true",help="Mine and correct 100 real alpha train failures on GPU 2")
    options.add_argument("--balanced",action="store_true",help="Balance true alpha errors by family and failing turn on GPU 2")
    options.add_argument("--recovery",action="store_true",help="Single A/B/C recovery study, pinned GPU 2, no promotion")
    options.add_argument("--process-grpo",action="store_true",help="Queue process-reward GRPO on GPU 2 behind the existing controller")
    options.add_argument("--grpo-chain",action="store_true",help="After the existing GRPO run, mine and train ten fresh 100-error cohorts")
    options.add_argument("--decision-grpo",action="store_true",help="Matched B/C/D decision GRPO from frozen alpha on GPU 2")
    options.add_argument("--adaptive",action="store_true",help="Review actual train failures, edit the OSS prompt and compare against alpha")
    parser.add_argument("--cycles",type=int,default=1,help="Total adaptive cycles including previously completed cycles")
    choice=parser.parse_args()
    start(choice.three_shot,choice.alpha,choice.omission,choice.lower_rate,choice.sequential,choice.error_turn,
          choice.balanced,choice.adaptive,choice.cycles,choice.recovery,choice.process_grpo,choice.grpo_chain,choice.decision_grpo)
