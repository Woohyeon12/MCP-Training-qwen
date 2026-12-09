"""Run on the KTL host. This launcher only ever assigns physical GPU 2."""
import sys,subprocess,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docker_run import (CONFIG,ROOT,PRIVATE_KERNEL_CACHE,KERNEL_CACHE,output,mount_args,prepare_kernel_cache)

RUN=ROOT/"runs/alpha-grpo-v3-200"
NAME=CONFIG["docker_container"]+"-grpo-v3-mixed200"
SCRIPT="ops/grpo_v3_200/controller.py"


def start():
    assert ROOT==Path("/root/swh_works/ktl/training/mcp-qlora-search")
    if CONFIG["gpu_indices"]!=[2] or len(CONFIG["gpu_uuids"])!=1 or RUN.is_symlink():
        raise RuntimeError("Unassigned GPU or redirected output")
    uid=CONFIG["gpu_uuids"][0]
    image=CONFIG["docker_image"]
    if (output("nvidia-smi","-i","2","--query-gpu=uuid","--format=csv,noheader")!=uid or
        output("docker","image","inspect",image,"--format","{{.Id}}")!=image):
        raise RuntimeError("GPU UUID or Docker image mismatch")
    RUN.mkdir(exist_ok=True)
    overlay=RUN/"runtime-common.py"
    cfg=(ROOT/"src/common.py").read_bytes()+(
        '\nRUN = ROOT / "runs" / "alpha-grpo-v3-200"\n'
        'CFG["docker_container"] = '+repr(NAME)+'\n'
        'CAMPAIGN = RUN / "feedback-cycles"\nFEEDBACK_AREA = RUN\n').encode()
    if not overlay.exists():
        with overlay.open("xb") as out:
            out.write(cfg)
    if overlay.is_symlink() or overlay.read_bytes()!=cfg:
        raise RuntimeError("Runtime configuration mismatch")
    if output("docker","ps","-a","--filter",f"name=^/{NAME}$","--format","{{.Names}}"):
        info=json.loads(output("docker","inspect",NAME))[0]
        devices=info["HostConfig"]["DeviceRequests"] or []
        if (info["Config"]["Labels"].get("ktl.mcp.project")!=str(ROOT) or info["Image"]!=image or
            info["HostConfig"]["NetworkMode"]!="none" or len(devices)!=1 or devices[0]["DeviceIDs"]!=[uid] or
            info["Config"]["Cmd"]!=["-B","-u",SCRIPT] or
            not any(m["Source"]==str(RUN) and m["Destination"]==str(RUN) and m["RW"] for m in info["Mounts"])):
            raise RuntimeError("Container identity changed")
        if not info["State"]["Running"] and not (RUN/"complete.json").exists():
            subprocess.run(["docker","start",NAME],check=True)
        print(NAME)
        return
    prepare_kernel_cache()
    env={"KTL_RUN_CONTAINER":NAME,"KTL_RUN_IMAGE":image,"KTL_THREE_SHOT_RUN":"process_grpo",
         "CUDA_VISIBLE_DEVICES":uid,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "PYTHONDONTWRITEBYTECODE":"1","TOKENIZERS_PARALLELISM":"false",
         "PYTHONPATH":":".join(map(str,(ROOT/"src",ROOT/"refinement",ROOT/"ops",CONFIG["runtime_support"])))}
    cmd=["docker","run","-d","--pull","never","--name",NAME,"--init","--restart","on-failure:3",
         "--network","none","--shm-size","16g","--gpus",f"device={uid}","--workdir",str(ROOT),
         "--label",f"ktl.mcp.project={ROOT}","--log-opt","max-size=20m","--log-opt","max-file=2"]
    for k,v in env.items():
        cmd.extend(["--env",k+"="+v])
    for path in ("/root/swh_works","/root/.local/share/uv/python"):
        cmd.extend(mount_args(path,readonly=True))
    for path in (RUN,ROOT/"runtime"):
        cmd.extend(mount_args(path))
    cmd.extend(["--mount",f"type=bind,src={overlay},dst={ROOT}/src/common.py,readonly",
                "--mount",f"type=bind,src={PRIVATE_KERNEL_CACHE},dst={KERNEL_CACHE}",
                "--entrypoint",CONFIG["teacher_python"],image,"-B","-u",SCRIPT])
    subprocess.run(cmd,check=True)
    print(NAME)


if __name__=="__main__":
    start()
