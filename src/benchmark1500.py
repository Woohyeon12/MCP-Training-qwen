# 저장된 후보의 NF4+LoRA 가중치를 평가용 BF16 체크포인트로 내보내고, 동일한 1,500문항의 다중 턴 도구 실행 결과를 재채점한다.
"""Use the historical KTL multi-turn evaluator with each trial's actual NF4+LoRA weights."""
import argparse
import contextlib
import gzip
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import types
import urllib.request
from collections import Counter
from pathlib import Path

from common import CFG, ROOT, RUN, data_digest, digest, read, utc, write
from machine import cuda_idle, environment, proc_record, recorded_teacher, same_process
from retention import owned_path

WORK = Path(CFG["base_model"]).parents[1]
ORIGINAL = WORK / "mcp-trajectory-qlora-20261110"
DONOR = Path(CFG["source"])
CASES = ORIGINAL / "evaluation/cases.private.jsonl"
CASE_SHA = "4bf4e2de6970651bf0654fa705b78838f1ebf1b960b2b12e096a4fe5db1237bd"
EVAL_SHA = "bd0cde5aa9d4cd718c1fc0370354e0105792bb70964bc842a144f22ce5da59aa"
EXPORT_SHA = "9832c167abbb8b1b46be9e1b01b4999e60bf7974dc4b3374d9298ea9a09d9a1f"
VERIFY_SHA = "247cc1a9fb88b8f7e5f2b5b5fa5f567e796658638f4d0b7d29f4bb70e654b678"
LEGACY_PROTOCOL = "ktl_closed_loop_policy_1500_v1"
PROTOCOL = "ktl_closed_loop_policy_1500_v2"
GROUPS = {"practical_lookup":400,"practical_behavior_proxy":100,"generated":1000}
PORT = 18974


# 평가셋과 실행 트랙을 조합해 실전 조회 400, 실전 행동 100, 생성형 1,000 중 한 그룹을 선택한다.
def group(case):
    if case["dataset"] == "generated1000" and case["track"] == "policy":
        return "generated"
    if case["dataset"] == "curated500":
        if case["track"] == "behavior":
            return "practical_behavior_proxy"
        if case["track"] in ("end_to_end","continuation"):
            return "practical_lookup"
    raise ValueError("Unknown original benchmark stratum")


# 동결한 문항 파일의 지문, ID 고유성, 그룹별 문항 수를 검산한다.
def cases():
    if digest(CASES) != CASE_SHA or read(ORIGINAL/"evaluation/cases_audit.json")["sha256"] != CASE_SHA:
        raise ValueError("Historical 1,500-item panel changed")
    with CASES.open(encoding="utf-8") as f:
        rows = list(map(json.loads,f))
    identifiers = {r["id"] for r in rows}
    if (len(identifiers) != 1500 or Counter(map(group,rows)) != GROUPS or
        not all(re.fullmatch(r"[a-zA-Z0-9_-]+",i) for i in identifiers)):
        raise ValueError("Incomplete or duplicate benchmark cases")
    return rows


# 평가 코드와 스냅샷, 정답, 첫 입력 프롬프트 지문을 보관하고 학습 풀과의 ID·질문 중복을 확인한다.
def pin_benchmark():
    panel = cases()
    # Keep one reproducible copy of the closed-loop scorer, frozen database inputs and labels.
    release = WORK/"mcp-tool-policy-study-20261103/release_v1"
    db = WORK/"mcp-four-source-1000-20261102"
    ref = RUN/"provenance/policy1500"
    files = [CASES,ORIGINAL/"evaluation/cases_audit.json",*(ORIGINAL/n for n in
             ("run_eval.py","history_adapter.py","policy_parse.py","protocol.py","output_contracts.py")),
             WORK/"mcp-35b-9000-eval-20261106/evaluation_core.py",WORK/"mcp-35b-9000-eval-20261106/benchmark_common.py",
             WORK/"mcp-methodology-process-1000-20261109/planning_v2/release/runtime/interface.py",
             release/"replay_server.py",release/"tool_catalog.json",db/"mcp_four_source.py",
             db/"source/expanded_patent_company_snapshot.json",db/"source/papers_db_hydrated_v4.jsonl",
             *sorted((db/"source").glob("portal_news_shard*.jsonl")),
             DONOR/"export_for_matched_eval.py",DONOR/"verify_for_matched_eval.py",DONOR/"source/val.jsonl"]
    with (DONOR/"source/val.jsonl").open() as f:
        first=json.loads(next(f))["input"]["id"]
    files.append(DONOR/"episodes/val"/(first+".json"))
    # 평가 명세와 도구 데이터 파일을 원천 지문으로 묶어 후보별로 다른 문제를 보게 되는 상황을 검출한다.
    manifest={}
    for origin in files:
        key=str(origin.relative_to(WORK))
        target=ref/"files"/key
        sha=digest(origin)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temp=target.with_name("."+target.name+".tmp")
            shutil.copyfile(origin,temp)
            temp.replace(target)
        if digest(target)!=sha:
            raise ValueError("Archived benchmark input mismatch: "+key)
        manifest[key]=sha
    if (digest(ORIGINAL/"run_eval.py")!=EVAL_SHA or digest(DONOR/"export_for_matched_eval.py")!=EXPORT_SHA
        or digest(DONOR/"verify_for_matched_eval.py")!=VERIFY_SHA):
        raise ValueError("Historical upstream implementation changed")
    prompts=ref/"initial-prompt-sha.json"
    if not prompts.exists():
        hashes={}
        for c in panel:
            base=read(ORIGINAL/"evaluation/results/nf4_base"/(c["id"]+".json"))
            hashes[c["id"]]=base["decisions"][0]["prompt_sha256"]
        write(prompts,hashes)
    if set(read(prompts))!={c["id"] for c in panel}:
        raise ValueError("Incomplete original prompt fingerprints")
    from data import question
    with (DONOR/"delivery/train.messages.jsonl").open(encoding="utf-8") as stream:
        train_rows=list(map(json.loads,stream))
    train_ids={r["id"] for r in train_rows}
    train_questions={question(r) for r in train_rows}
    overlap={"ids":sum(c["id"] in train_ids for c in panel),
             "normalized_question":sum(question({"messages":[{"role":"user","content":c["question"]}]}) in train_questions for c in panel)}
    meta={"protocol":LEGACY_PROTOCOL,"n":len(panel),"cases_sha256":CASE_SHA,"evaluator_sha256":EVAL_SHA,
          "groups":GROUPS,"files":manifest,"used_for_model_selection":True,"max_new_tokens":3072,
          "context":32768,"seed":42,"metric":"policy_success","premature_denominator":1500,
          "original_prompt_fingerprints_sha256":digest(prompts),"overlap_with_training_pool":overlap}
    if (ref/"manifest.json").exists() and read(ref/"manifest.json")!=meta:
        raise ValueError("Frozen benchmark inputs changed")
    write(ref/"manifest.json",meta)
    decision_path=ref/"decision-parser-v2.json"
    decision_meta={"protocol":PROTOCOL,"original_manifest_sha256":digest(ref/"manifest.json"),
                   "decision_parser_sha256":digest(ROOT/"src/policy_decisions.py"),
                   "client_sha256":digest(ROOT/"src/policy_client.py")}
    if decision_path.exists() and read(decision_path)!=decision_meta:
        raise ValueError("The active decision parser differs from its frozen version")
    if not decision_path.exists():write(decision_path,decision_meta)
    return meta


# 소유 경로 규칙에 맞는 후보만 받아 그 후보에게 할당된 임시 평가 폴더를 찾는다.
def job_for(trial):
    if (trial.parent.name!="trials" or trial.parent.parent.parent!=RUN or
        not re.fullmatch(r"round-\d{2}",trial.parent.parent.name) or not re.fullmatch(r"\d{2}",trial.name)):
        raise ValueError("Unowned trial")
    cache=ROOT/"runtime/policy1500"
    if RUN.name!="search-01":
        cache=cache/RUN.name
    return owned_path(ROOT,cache/(trial.parent.parent.name+"-"+trial.name))


# 임시 체크포인트를 실험·후보·어댑터 해시에 귀속시켜 다른 가중치로 재개하는 오류를 잡는다.
def bind_job(trial,sha):
    job=job_for(trial)
    expected={"trial":str(trial),"adapter_sha256":sha,"cases_sha256":CASE_SHA,"protocol":PROTOCOL}
    receipt=job/"owner.json"
    if job.exists() and (not receipt.exists() or read(receipt)!=expected):
        raise ValueError("Temporary export belongs to another trial")
    write(receipt,expected)
    return job


# 고정한 원본 스크립트의 해시를 확인한 뒤 내보내기 또는 검증용 모듈로 불러온다.
def upstream_module(name,script,expected_sha,job):
    if digest(script)!=expected_sha:
        raise ValueError("Upstream export code mismatch")
    module=types.ModuleType(name)
    module.__file__=str(job/script.name)
    exec(compile(script.read_bytes(),str(script),"exec"),module.__dict__)
    return module


# 실제 학습 어댑터를 병합해 내보내고 디스크에 기록된 텐서까지 다시 확인한 뒤 verified 기록을 쓴다.
def export_weights(trial,sha):
    import fcntl
    job=bind_job(trial,sha)
    with (job/"export.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (job/"verified.json").exists():
            if read(job/"verified.json")!=read(job/"owner.json"):
                raise ValueError("Export owner mismatch")
            return
        fit=trial/"fit"
        if read(fit/"status.json")["stage"]!="completed" or digest(fit/"final_adapter/adapter_model.safetensors")!=sha:
            raise ValueError("Adapter not ready or fingerprint mismatch")
        # 용량이 큰 BF16 내보내기 전에 후보 가중치와 사용 가능한 저장 공간을 확인한다.
        if shutil.disk_usage(job).free < 84*1024**3:
            raise RuntimeError("Insufficient space for one temporary BF16 checkpoint")
        refs=job/"inputs"
        for link,target in [(refs/"runs/train",fit),(refs/"source",DONOR/"source"),(refs/"episodes",DONOR/"episodes")]:
            link.parent.mkdir(parents=True,exist_ok=True)
            if link.is_symlink() and link.resolve(strict=True)==target.resolve(strict=True):
                continue
            if link.exists() or link.is_symlink():
                raise ValueError("Unexpected export input")
            link.symlink_to(target,target_is_directory=True)
        sys.path.insert(0,str(ORIGINAL))
        dest=job/"exports"
        if not (dest/"EXPORT_COMPLETE.json").exists():
            exporter=upstream_module("ktl_merged_export",DONOR/"export_for_matched_eval.py",EXPORT_SHA,job)
            exporter.ROOT,exporter.BASE,exporter.ADAPTER,exporter.OUT=refs,Path(CFG["base_model"]),fit/"final_adapter",dest
            exporter.main()
        verifier=upstream_module("ktl_verify_export",DONOR/"verify_for_matched_eval.py",VERIFY_SHA,job)
        verifier.E,verifier.FT=dest,dest/"nf4_dequant_ft"
        verifier.main()
        proof=read(dest/"serialized_checkpoint_verification.json")
        ledger=read(dest/"EXPORT_COMPLETE.json")
        if (not proof["passed"] or ledger["adapter"]!=str(fit/"final_adapter") or
            proof["adapter_tensors_verified_against_merge_ledger"]!=ledger["adapter_keys_merged"]):
            raise ValueError("Serialized checkpoint did not verify")
        write(trial/"policy1500/export-receipt.json",{"adapter_sha256":sha,"report":proof,
              "export_code_sha256":EXPORT_SHA,"verify_code_sha256":VERIFY_SHA,"bytes":ledger["bytes_per_model"]})
        write(job/"verified.json",read(job/"owner.json"))


# 평가용 vLLM 서버에 로컬 요청을 보낸다. 모델 준비 여부와 로짓 검사에도 사용한다.
def query_api(route,payload=None):
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/{route}",
        data=None if payload is None else json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=120 if payload else 5) as reply:
        return json.load(reply)


# 가중치·GPU 수·출력 조건이 같은 평가 서버를 준비하고 로짓 응답을 검사한다. 평가가 끝나면 이 서버를 정리한다.
@contextlib.contextmanager
def serving(job,out,*,sampled_logprobs=False):
    model=job/"exports/nf4_dequant_ft"
    limits=CFG["evaluation_serving"]
    tp=len(CFG["gpu_uuids"])
    argv=[CFG["teacher_python"],"-m","vllm.entrypoints.cli.main","serve",str(model),
          "--host","127.0.0.1","--port",str(PORT),"--served-model-name","ktl-method-eval","--dtype","bfloat16",
          "--tensor-parallel-size",str(tp),"--max-model-len","32768","--max-num-seqs",str(limits["max_num_seqs"]),
          "--max-num-batched-tokens",str(limits["max_batched_tokens"]),"--gpu-memory-utilization",str(limits["memory_utilization"]),"--enforce-eager",
          "--language-model-only","--generation-config","vllm","--max-logprobs","64"]
    # Rollout probabilities must include the sampling temperature. Keep historical evaluation unchanged.
    if sampled_logprobs:
        argv.extend(["--logprobs-mode","processed_logprobs"])
    hardware={"gpu_uuids":CFG["gpu_uuids"],"tensor_parallel_size":tp,"docker_image":CFG["docker_image"],
              "dtype":"bfloat16","context":32768,"max_new_tokens":3072,**limits}
    # 진행 중인 한 평가에 서로 다른 추론 환경의 문항이 섞이는 것을 막는다.
    receipt=out/"hardware.json"
    if sampled_logprobs:
        hardware["logprobs_mode"]="processed_logprobs"
    if receipt.exists() and read(receipt)!=hardware and (out/"pending").is_dir() and any((out/"pending").glob("*.json")):
        raise ValueError("Cannot mix evaluation hardware within an in-progress panel")
    write(receipt,hardware)
    record=recorded_teacher(argv,out/"serve.log")
    child=None
    if not record:
        cuda_idle(CFG["gpu_indices"])
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1",PORT))==0:
                raise RuntimeError("Evaluation port is in use")
        with (out/"serve.log").open("a") as log:
            child=subprocess.Popen(argv,cwd=job,env=environment(CFG["gpu_uuids"],"policy-serve"),
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(100):
            record=proc_record(child.pid)
            if record and record["argv"]==argv:
                break
            time.sleep(0.05)
        else:
            child.terminate()
            child.wait(timeout=60)
            raise RuntimeError("Evaluation process identity unavailable")
    write(out/"serve-process.json",record)
    try:
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            if not same_process(record):
                raise RuntimeError("Evaluation server exited; see serve.log")
            try:
                if any(m["id"]=="ktl-method-eval" and m["root"]==str(model) for m in query_api("models")["data"]):
                    break
            except (OSError,ValueError):
                pass
            time.sleep(3)
        else:
            raise TimeoutError("Evaluation server startup timed out")
        import math
        fp=read(job/"exports/unmerged_logit_fingerprints.json")
        response=query_api("completions",{"model":"ktl-method-eval","prompt":fp["prompt_ids"],"max_tokens":1,
                           "temperature":0,"seed":42,"logprobs":32,"return_tokens_as_token_ids":True})
        values=response["choices"][0]["logprobs"]["top_logprobs"][0].values()
        if len(values)<24 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Evaluation model returned invalid logits")
        yield
    finally:
        if same_process(record) and os.getpgid(record["pid"])==record["pid"]:
            os.kill(record["pid"], signal.SIGTERM)
            deadline=time.monotonic()+100
            while same_process(record) and time.monotonic()<deadline:
                time.sleep(1)
            if same_process(record) and os.getpgid(record["pid"])==record["pid"]:
                os.killpg(record["pid"],signal.SIGKILL)
        if child:
            child.wait(timeout=45)


# 문항·모델·첫 입력 해시를 대조한 후 실행 이력을 재채점한다. 근거 확보, 조기 종료, 실행 오류 없는 성공을 각각 센다.
def count_result(case,row,tag,expected_prompt,grade):
    if (row["id"]!=case["id"] or row["model"]!=tag or row["dataset"]!=case["dataset"] or
        row["track"]!=case["track"] or not row["decisions"] or row["decisions"][0]["prompt_sha256"]!=expected_prompt):
        raise ValueError("Candidate, prompt or case mismatch: "+case["id"])
    calculated=grade(case,row)
    # 모델이 종료했지만 필요한 근거가 남으면 조기 종료다. 근거 확보와 실행 오류 여부는 별도로 채점한다.
    premature=bool(row["stopped"] and calculated["missing_gold_ids"])
    strict=bool(calculated["policy_success"] and not row["execution_errors"])
    if (row["policy_success"]!=calculated["policy_success"] or premature!=row["premature_finish"]
        or strict!=row["strict_execution_success"]):
        raise ValueError("Original scorer disagrees on replay: "+case["id"])
    return {"correct":int(calculated["policy_success"]),"premature":int(premature),"strict_correct":int(strict),
            "format_error":int("output_parse_failure" in row["flags"]),
            "capped":int(any(d["finish_reason"]=="length" for d in row["decisions"])),"n":1}


# 문항을 한 건씩 재채점하며 그룹별 합계와 고정 분모를 검증한다. 선택적으로 원본 응답도 압축 기록에 담는다.
def aggregate(panel,stream,tag,prompts,grade,output=None):
    groups={k:Counter() for k in GROUPS}
    seen=set()
    for case,row in zip(panel,stream,strict=True):
        if case["id"] in seen:
            raise ValueError("Repeated case")
        seen.add(case["id"])
        groups[group(case)].update(count_result(case,row,tag,prompts[case["id"]],grade))
        if output is not None:
            output.write((json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    if {k:v["n"] for k,v in groups.items()}!=GROUPS:
        raise ValueError("All fixed denominators must be complete before scoring")
    totals={k:sum(v[k] for v in groups.values()) for k in ("n","correct","premature","strict_correct","format_error","capped")}
    return {**totals,"metric_protocol":PROTOCOL,"cases_sha256":CASE_SHA,"by_group":{k:dict(v) for k,v in groups.items()}}


# 기존 비교 모델에 사용한 근거 기반 채점 함수를 불러와 동일한 기준을 적용한다.
def grade_function():
    sys.path.insert(0,str(WORK/"mcp-35b-9000-eval-20261106"))
    from evaluation_core import grade_policy
    return grade_policy


# 기존 완료 결과 또는 문항별 중간 결과를 재사용한다. 전 문항의 점수와 압축본 재검증을 통과하면 임시 가중치를 정리한다.
def validate(trial,sha,launch,*,during_serving=None):
    out=trial/"policy1500"
    out.mkdir(exist_ok=True)
    tag=f"ktl-search-{trial.parent.parent.name}-{trial.name}-{sha[:16]}"
    binding={"model":tag,"adapter_sha256":sha,"cases_sha256":CASE_SHA,"evaluator_sha256":EVAL_SHA,
             "max_tokens":3072,"protocol":PROTOCOL}
    bound=out/"binding.json"
    old_binding={**binding,"protocol":LEGACY_PROTOCOL}
    from policy_decisions import VERSION as decision_version
    binding.update(decision_parser_version=decision_version,decision_parser_sha256=digest(ROOT/"src/policy_decisions.py"))
    previous = read(bound) if bound.is_file() else None
    corrected_summary=None
    if previous == old_binding:
        if (out/"summary.json").is_file():
            from score_replay import rescore_trial
            corrected_summary=rescore_trial(out)["corrected"]
        else:
            # An interrupted legacy run keeps its raw outputs and original binding.
            bound=out/"binding-v2.json"
            if bound.exists() and read(bound)!=binding:raise ValueError("Different resumed decision parser")
            write(bound,binding)
    elif previous is not None and previous!=binding:
        raise ValueError("Previous evaluation belongs to different weights or protocol")
    else:
        write(bound,binding)
    panel=cases()
    pending=owned_path(RUN,out/"pending")
    archive=out/"episodes.jsonl.gz"
    report=out/"summary.json"
    job=job_for(trial)
    # 문항별 결과가 모두 있으면 추론을 다시 시작하지 않고 보관·검산 단계로 넘어간다.
    need_panel=not report.exists() and not all((pending/(c["id"]+".json")).is_file() for c in panel)
    if need_panel or during_serving is not None:
        bind_job(trial,sha)
        import fcntl
        with (job/"export.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
        if not (job/"verified.json").exists():
            cuda_idle(CFG["gpu_indices"])
            args=[CFG["train_python"],"-B","-u",str(ROOT/"src/benchmark1500.py"),"--export",str(trial),"--sha",sha]
            proc=launch(args,ROOT/"runtime/policy-export/work",environment(CFG["gpu_uuids"][:1],"policy-export"),out/"export.log")
            if proc.wait():
                raise RuntimeError("Checkpoint export failed; see policy1500/export.log")
        if read(job/"verified.json")!=read(job/"owner.json"):
            raise ValueError("Unverified temporary evaluation model")
        with serving(job,out):
            if during_serving is not None:
                during_serving()
            if need_panel:
                args=[CFG["teacher_python"],"-B","-u",str(ROOT/"src/policy_client.py"),"--model",tag,"--port",str(PORT),
                      "--workers",str(CFG["evaluation_serving"]["workers"]),"--max-new","3072","--vllm","--out",str(pending)]
                proc=launch(args,job,environment([],"policy-client"),out/"evaluate.log")
                if proc.wait():
                    raise RuntimeError("Closed-loop evaluator failed; see policy1500/evaluate.log")
    if not report.exists():
        original=read(pending/"run_config.json")
        if (original["cases_sha256"]!=CASE_SHA or original["evaluator_sha256"]!=EVAL_SHA or original["args"]["model"]!=tag
                or (previous != old_binding and original.get("decision_parser_sha256")!=binding["decision_parser_sha256"])):
            raise ValueError("Unbound closed-loop outputs")
        write(out/"run_config.json",original)
        prompts=read(RUN/"provenance/policy1500/initial-prompt-sha.json")
        tmp=archive.with_name(".episodes.jsonl.gz.tmp")
        with tmp.open("wb") as sink:
            with gzip.GzipFile(filename="",fileobj=sink,mode="wb",compresslevel=3,mtime=0) as packed:
                from score_replay import inputs
                from policy_decisions import regrade
                _,_,parser,grade=inputs()
                rows=(regrade(c,read(pending/(c["id"]+".json")),parser,grade)[0] for c in panel)
                summary=aggregate(panel,rows,tag,prompts,grade,packed)
            sink.flush()
            os.fsync(sink.fileno())
        tmp.replace(archive)
        # 보관한 예측을 다시 읽고 같은 집계가 나오는지 확인한 뒤에만 완료 결과를 인정한다.
        with gzip.open(archive,"rt",encoding="utf-8") as src:
            if aggregate(panel,map(json.loads,src),tag,prompts,grade_function())!=summary:
                raise ValueError("Consolidated decisions failed independent replay")
        write(report,{"summary":summary,"adapter_sha256":sha,"predictions_sha256":digest(archive)})
    proof=read(report)
    if proof["adapter_sha256"]!=sha or proof["predictions_sha256"]!=digest(archive):
        raise ValueError("Stored full-panel result changed")
    if pending.exists():
        permitted={c["id"]+".json" for c in panel}|{"progress.json","summary.json","run_config.json","fatal.json"}
        if any(f.is_symlink() or not f.is_file() or f.name not in permitted for f in pending.iterdir()):
            raise ValueError("Unexpected staged result file")
        for f in pending.iterdir():
            f.unlink()
        pending.rmdir()
    if job.exists():
        bind_job(trial,sha)
        if read(job/"verified.json")!=read(job/"owner.json"):
            raise ValueError("Refusing to clean unowned evaluation checkpoint")
        service_receipt=out/"serve-process.json"
        if service_receipt.exists():
            active=read(service_receipt)
            if same_process(active):
                if (str(job/"exports/nf4_dequant_ft") not in active["argv"] or
                    os.getpgid(active["pid"])!=active["pid"] or
                    Path(f"/proc/{active['pid']}/fd/1").readlink()!=out/"serve.log"):
                    raise RuntimeError("Unrecognized evaluation service")
                os.kill(active["pid"],signal.SIGTERM)
                deadline=time.monotonic()+100
                while same_process(active) and time.monotonic()<deadline:
                    time.sleep(1)
                if same_process(active):
                    raise RuntimeError("Evaluation checkpoint remains in use")
        shutil.rmtree(job)
        write(out/"temp-weights-released.json",{"utc":utc(),"adapter_sha256":sha,"archive_sha256":proof["predictions_sha256"]})
    return corrected_summary or proof["summary"]


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--export",type=Path,required=True)
    p.add_argument("--sha",required=True)
    args=p.parse_args()
    # 구 제어기가 훈련을 끝내고 첫 내보내기를 요청한 시점에만 새 제어기로 넘긴다.
    # Docker의 on-failure 재시작이 저장된 어댑터에서 검증을 이어받는다. 실행 중 학습 프로세스에는 신호를 보내지 않는다.
    switch=RUN/"curriculum/activation-v2.json"
    if switch.is_file() and os.environ.get("KTL_DECISION_CONTROLLER")!="decision_contrasts_v2":
        handoff=read(switch)
        if (os.environ.get("KTL_RUN_CONTAINER")==CFG["docker_container"] and
                str(args.export)==handoff["legacy_trial"] and read(args.export/"fit/status.json")["stage"]=="completed"):
            write(RUN/"curriculum/handoff-checkpoint.json",{"sha256":args.sha,"trial":str(args.export),"utc":utc()})
            print("Saved legacy training checkpoint ready for the v2 Docker controller.",flush=True)
            sys.exit(75)
    export_weights(args.export,args.sha)
