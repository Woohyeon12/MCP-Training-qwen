# GPU 할당, 실행 환경, 로컬 OSS 서버를 관리한다. GPU 번호는 컨테이너에서 달라질 수 있어 물리 장치를 UUID로 식별한다.
"""Own only this experiment's localhost service and CUDA process groups."""
import contextlib
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from common import CFG, ROOT, RUN, read, write


# nvidia-smi에서 GPU UUID별 현재 메모리 사용량을 MiB 단위로 읽는다.
def gpu_usage():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used",
                                   "--format=csv,noheader,nounits"], text=True)
    return {uid.strip(): int(mb) for uid, mb in (line.split(",") for line in raw.splitlines())}


# 컨테이너와 이미지 식별자, 실제로 보이는 GPU 집합을 설정과 대조한다.
def verify_docker_gpu():
    # Device indices in an isolated container can start at zero independently of the host index.
    if (not Path("/.dockerenv").exists() or os.environ.get("KTL_RUN_CONTAINER") != CFG["docker_container"]
            or os.environ.get("KTL_RUN_IMAGE") != CFG["docker_image"]
            or set(gpu_usage()) != set(CFG["gpu_uuids"])):
        raise RuntimeError("Start this run with ops/docker_run.py and the configured GPU UUID only")


# 해당 물리 GPU가 보이고 메모리 사용량이 기준 아래로 내려갈 때까지 기다려 모델 교체를 직렬화한다.
def cuda_idle(indices, timeout=600):
    owners = dict(zip(CFG["gpu_indices"], CFG["gpu_uuids"], strict=True))
    required = [owners[i] for i in indices]
    deadline = time.monotonic() + timeout
    while True:
        devices = gpu_usage()
        if not required or any(uid not in devices for uid in required):
            raise RuntimeError("The assigned physical GPU is not visible")
        if all(devices[uid] < 256 for uid in required):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU still occupied: {[(u, devices[u]) for u in required]}")
        time.sleep(5)


# 역할별 캐시·드라이버·오프라인 환경과 CUDA 가시 장치를 설정한다. CPU 전용 평가 클라이언트에는 빈 장치 목록을 준다.
def environment(ids, role):
    if not set(ids).issubset(CFG["gpu_uuids"]):
        raise ValueError("Worker requested an unassigned GPU")
    support = Path(CFG["runtime_support"])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
               KTL_BENCHMARK_TEXT_ONLY="1", NCCL_SOCKET_IFNAME="=lo", NCCL_IB_DISABLE="1", NCCL_NET="Socket",
               PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(support), str(ROOT / "src"), env.get("PYTHONPATH", "")]))
    env["LD_PRELOAD"] = str(support / "libvirtual_net_path.so")
    in_docker = os.environ.get("KTL_RUN_CONTAINER") == CFG["docker_container"]
    # 호스트의 드라이버가 컨테이너에 연결된 실제 경로를 Triton에 전달한다.
    if in_docker:
        driver_dir = Path("/usr/lib/x86_64-linux-gnu")
        if not (driver_dir / "libcuda.so.1").is_file():
            raise RuntimeError("NVIDIA driver library missing from experiment container")
        env["TRITON_LIBCUDA_PATH"] = str(driver_dir)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [env.get("LD_LIBRARY_PATH"), str(driver_dir)]))
    for key, name in {"TRITON_CACHE_DIR":"triton", "CUDA_CACHE_PATH":"cuda",
                      "TORCHINDUCTOR_CACHE_DIR":"inductor", "VLLM_CACHE_ROOT":"vllm",
                      "VLLM_CONFIG_ROOT":"config", "UNSLOTH_COMPILE_LOCATION":"unsloth"}.items():
        path = ROOT / "runtime" / role / name
        # 호스트에서 빌드한 커널의 경로가 남을 수 있어 학습·내보내기용 컴파일 결과는 Docker 전용 하위 디렉터리를 쓴다.
        if in_docker and role in {"train", "policy-export"} and name in {"inductor", "triton", "unsloth"}:
            # Compiled host graphs embed absolute kernel paths. Build them inside the writable container mount.
            path = path / "docker"
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


# PID, 시작 시각을 나타내는 커널 틱, 실행 인수를 묶는다. 이미 종료된 프로세스는 제외한다.
def proc_record(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if raw[0] == "Z":
            return None
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return {"pid": pid, "start_ticks": raw[19], "argv": [v.decode() for v in argv if v]}
    except (FileNotFoundError, ProcessLookupError):
        return None


# 같은 PID가 재사용될 수 있어 저장된 시작 틱까지 비교한다.
def same_process(receipt):
    current = proc_record(receipt["pid"])
    return current is not None and current["start_ticks"] == receipt["start_ticks"]


# 지정 로그로 출력하는 프로세스 그룹의 리더 중 실행 인수가 정확히 같은 서버를 찾는다.
def recorded_teacher(argv, log):
    candidates = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            if (entry / "fd/1").readlink() != log or os.getpgid(int(entry.name)) != int(entry.name):
                continue
            info = proc_record(int(entry.name))
            if info and info["argv"] == argv:
                candidates.append(info)
        except (OSError, ValueError):
            continue
    if len(candidates) > 1:
        raise RuntimeError("Multiple project-owned teacher servers")
    return candidates[0] if candidates else None


# 로컬 OSS의 OpenAI 호환 API에 JSON을 보내고 응답을 읽는다.
def api(route, payload=None, timeout=20):
    url = f"http://127.0.0.1:{CFG['teacher_port']}/v1/{route}"
    request = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


# 필요한 동안만 OSS 서버를 띄우거나 동일한 서버에 재연결한다. 모델 준비를 확인하고 작업 후 해당 프로세스만 내린다.
@contextlib.contextmanager
def teacher(folder,max_model_len=16384):
    record_path = RUN / "teacher-process.json"
    record = read(record_path) if record_path.exists() else None
    proc = None
    argv = [CFG["teacher_python"], "-m", "vllm.entrypoints.cli.main", "serve", CFG["teacher_model"],
            "--host", "127.0.0.1", "--port", str(CFG["teacher_port"]), "--served-model-name", CFG["teacher_alias"],
            "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.94", "--max-model-len", str(max_model_len),
            "--max-num-seqs", "4", "--max-num-batched-tokens", "4096", "--enforce-eager",
            "--enable-auto-tool-choice", "--tool-call-parser", "openai", "--reasoning-parser", "openai_gptoss"]
    if not (record and record["argv"] == argv and same_process(record)):
        record = recorded_teacher(argv, folder / "teacher.log")
        if record:
            write(record_path, record)
    if not record or not same_process(record) or record["argv"] != argv:
        cuda_idle([CFG["gpu_indices"][-1]])
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", CFG["teacher_port"])) == 0:
                raise RuntimeError("Teacher port already in use")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "teacher.log").open("a") as log:
            proc = subprocess.Popen(argv, cwd=ROOT / "runtime" if (ROOT / "runtime").is_dir() else ROOT,
                                    env=environment([CFG["gpu_uuids"][-1]], "teacher"), stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(100):
            record = proc_record(proc.pid)
            if record and record["argv"] == argv:
                break
            time.sleep(0.05)
        else:
            proc.terminate()
            proc.wait(timeout=60)
            raise RuntimeError("Teacher process identity unavailable after startup")
        write(record_path, record)
    try:
        deadline = time.monotonic() + 720
        while time.monotonic() < deadline:
            if not same_process(record):
                raise RuntimeError(f"Teacher exited; see {folder / 'teacher.log'}")
            try:
                if any(m["id"] == CFG["teacher_alias"] for m in api("models", timeout=4)["data"]):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(3)
        else:
            raise RuntimeError("Teacher startup timed out")
        yield
    finally:
        if same_process(record) and os.getpgid(record["pid"]) == record["pid"]:
            os.kill(record["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 90
            while same_process(record) and time.monotonic() < deadline:
                time.sleep(1)
            if same_process(record) and os.getpgid(record["pid"]) == record["pid"]:
                os.killpg(record["pid"], signal.SIGKILL)
        if proc is not None:
            proc.wait(timeout=45)
