# 실험을 재현할 때 대조할 코드, 학습 원천, 모델 지문과 패키지·드라이버 환경을 고정한다.
"""Pin the actual source and archive a content-addressed code revision once."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CFG, ROOT, RUN, data_digest, digest, read, write


# 해당 시점의 원래 파라미터 탐색 코드·설정·테스트 목록을 내용 해시로 식별해 보관한다. 세 주기 리뷰 구현은 별도 review-input 기록에도
# 고정된다.
def revision():
    files = sorted((ROOT/"src").glob("*.py")) + sorted((ROOT/"config").glob("*"))
    files += sorted((ROOT/"ops").glob("*.py")) + sorted((ROOT/"tests").glob("*.py"))
    signature = {str(p.relative_to(ROOT)):digest(p) for p in files if p.is_file()}
    dest = RUN / "provenance/code" / data_digest(signature)
    for name, sha in signature.items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(ROOT / name, target)
        if digest(target) != sha:
            raise RuntimeError("Archived source mismatch")
    write(dest / "manifest.json", signature)
    return dest


# 원본 학습기, 토큰 파일, 인덱스, 메시지를 독립 파일 또는 재기록 시 복사되는 복제본으로 보존하고 지문을 검산한다.
def pin_inputs():
    source = Path(CFG["source"])
    dest = RUN / "provenance/source"
    ready = read(source / "data/READY.json")
    inputs = {"train.py":CFG["source_trainer_sha256"],"data/READY.json":digest(source / "data/READY.json")}
    for split, meta in ready["splits"].items():
        inputs[f"data/{split}.i32"] = meta["tokens_sha256"]
        inputs[f"data/{split}.index.json"] = meta["index_sha256"]
        inputs[f"delivery/{split}.messages.jsonl"] = meta["source_sha256"]
    for name, sha in inputs.items():
        origin, target = source / name, dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.samefile(origin):
            fd, scratch = tempfile.mkstemp(dir=target.parent, prefix="." + target.name + "-")
            os.close(fd)
            try:
                copytool = shutil.which("cp") if sys.platform.startswith("linux") else None
                if copytool:
                    subprocess.run([copytool,"--reflink=auto","--",str(origin),scratch], check=True)
                else:
                    shutil.copyfile(origin,scratch)
                if digest(Path(scratch)) != sha:
                    raise RuntimeError("Source changed while pinning " + name)
                os.replace(scratch,target)
            finally:
                Path(scratch).unlink(missing_ok=True)
        if digest(target) != sha:
            raise RuntimeError("Pinned input checksum mismatch: " + name)
    write(dest / "files.json", inputs)
    return dest


# 기본 모델과 교사 모델의 가중치 지문, Python 패키지 버전과 GPU 드라이버를 기록한다.
def capture_environment():
    models = {}
    for role in ("base_model","teacher_model"):
        path = Path(CFG[role])
        weights = sorted(path.glob("*.safetensors"))
        if not weights:
            raise ValueError("No source weight files at " + str(path))
        shards = {}
        for part in weights:
            meta = path / ".cache/huggingface/download" / (part.name + ".metadata")
            lines = meta.read_text().splitlines() if meta.exists() else []
            if len(lines) >= 2 and re.fullmatch("[0-9a-f]{64}",lines[1]):
                identity = {"revision":lines[0],"sha256":lines[1],"source":"download metadata"}
            else:
                identity = {"sha256":digest(part),"source":"local SHA-256"}
            shards[part.name] = {"bytes":part.stat().st_size,**identity}
        small = (list(path.glob("*.json")) + list(path.glob("*.jinja")))
        models[role] = {"path":str(path),"metadata_sha256":{p.name:digest(p) for p in sorted(small)},
                        "shards":shards}
    script = ("import json,sys,importlib.metadata as m; "
              "print(json.dumps({'python':sys.version,'packages':{d.metadata['Name']:d.version "
              "for d in m.distributions() if d.metadata['Name']}}))")
    versions = {k:json.loads(subprocess.check_output([CFG[k],"-c",script],text=True))
                for k in ("train_python","teacher_python")}
    gpus = subprocess.check_output(["nvidia-smi","-i",",".join(map(str,CFG["gpu_indices"])),
           "--query-gpu=index,uuid,name,memory.total,driver_version","--format=csv"],text=True).splitlines()
    receipt = {"platform":platform.platform(),"models":models,"runtimes":versions,"gpu_inventory":gpus,
               "seed":CFG["seed"]}
    archive = RUN / "provenance/environment.json"
    if archive.exists() and read(archive) != receipt:
        write(archive.parent/"environment-history"/(data_digest(receipt)+".json"),receipt)
    else:
        write(archive,receipt)
    return archive


# 실험 프로세스가 불러오는 Python·C 보조 코드와 컴파일된 라이브러리를 파일 지문으로 고정한다.
def pin_runtime_support():
    source = Path(CFG["runtime_support"])
    folder = RUN / "provenance/runtime-support"
    folder.mkdir(parents=True,exist_ok=True)
    files = {}
    for name in ("sitecustomize.py","hcx_text_loader.py","libvirtual_net_path.so","virtual_net_path.c"):
        src, dest = source / name, folder / name
        sha = digest(src)
        if not dest.exists():
            shutil.copyfile(src,dest)
        if digest(dest) != sha:
            raise RuntimeError("KTL runtime support changed: " + name)
        files[name] = sha
    write(folder/"files.json",files)
    return folder


if __name__ == "__main__":
    print(json.dumps({"code":str(revision()), "inputs":str(pin_inputs()),"environment":str(capture_environment()),
                      "runtime_support":str(pin_runtime_support())}))
