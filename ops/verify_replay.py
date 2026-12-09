# 이미 보관한 문항별 예측을 재채점한다. 데이터·모델·프롬프트 지문과 최고 모델 보관 여부도 함께 점검한다.
"""Reconstruct a trial's data selection and regrade its outputs using its archived implementation."""
import argparse
import gzip
import hashlib
import json
import re
import sys
import subprocess
from pathlib import Path

project = Path(__file__).resolve().parents[1]
run = project / "runs/search-01"


# 실험 당시 저장한 설정, 모델 소유권, 평가 결과 JSON을 읽는다.
def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


# 재현 검증에 실패한 조건을 위치별 메시지와 함께 중단 사유로 남긴다.
def require(condition, message):
    if not condition:
        raise ValueError(message)


# 지정한 주기·후보의 학습 표본과 어댑터, 프롬프트, 보관된 1,500개 실행 기록을 대조한 뒤 같은 점수가 재현되는지 검사한다.
def verify(round_number, slot):
    references = load(run / "provenance/replay.json")
    archived = Path(references["code"])
    source = Path(references["inputs"])
    sys.path.insert(0,str(archived/"src"))
    from common import data_digest, digest, params_file
    from data import nested_order
    from benchmark1500 import aggregate,CASE_SHA
    for name, checksum in load(archived/"manifest.json").items():
        require(digest(archived/name)==checksum,"Archived code hash mismatch")
    for name, checksum in load(source/"files.json").items():
        require(digest(source/name)==checksum,"Pinned dataset hash mismatch")
    folder = run / f"round-{round_number:02d}"
    trial = folder / "trials" / f"{slot:02d}"
    hp = params_file(trial/"parameters.py")
    config = load(trial/"fit/run_config.json")
    actual = config["training_arguments"]
    require(hp["epochs"] == actual["num_train_epochs"] and hp["learning_rate"] == actual["learning_rate"]
            and hp["train_examples"] == config["data"]["splits"]["train"]["n"], "Parameters disagree")
    if (trial/"proposal.json").is_file():
        proposal=load(trial/"proposal.json")
        require(hp==proposal["parameters"] and proposal["feedback_sha256"]==data_digest(load(folder/"proposal/feedback.json")),
                "Teacher feedback mismatch")
    else:
        prompts=run/f"curriculum/prompts/cycle-{round_number:02d}"
        parameters=load(prompts/"parameters.json")
        if slot in (30,31,32,33):prompts=prompts/"decision_contrasts_v2"
        ready=load(prompts/"review-ready.json")
        if ready.get("protocol") in ("five_candidate_error_review_v1","decision_contrasts_v2"):
            candidates=[load(folder/"trials"/f"{s:02d}"/"metrics.json") for s in parameters["slots"]]
            require(any(m["adapter_sha256"]==ready["adapter_sha256"] for m in candidates),
                    "Review diagnostic does not belong to the five evaluated models")
            if (prompts/"fit-anchor.json").is_file():
                # 기존 채점기와 현재 학습 경로는 각각 자신의 설정 디렉터리에서 검산한다.
                check=subprocess.run([sys.executable,"-B",str(project/"refinement/transition_retry.py"),
                                      str(round_number),"--verify-slot",str(slot)],cwd=project,
                                     capture_output=True,check=True,text=True)
                transition=json.loads(check.stdout)
                plan=transition["plan"]
                require(plan["review_parameter_winner"]["sha256"]==ready["adapter_sha256"]
                        and plan["parameters"]==hp, "Fitted parameters do not follow the paired selection")
            else:
                require(any(m["adapter_sha256"]==ready["adapter_sha256"] and m["parameters"]==hp for m in candidates),
                        "Paired treatment differs from its parameter winner")
        else:
            require(load(prompts/"review-input.json")["parameters"]==hp,"Mismatched historical parameters")
        require(slot in (21,22,23,30,31,32,33) and (prompts/f"prompt-{slot}.json").is_file(),"Missing paired curriculum treatment")
        prompt=load(prompts/f"prompt-{slot}.json")
        if prompt.get("authoring_protocol") in ("generalized_review_full_qa_v1","structure_targeted_cot_v1"):
            name=f"c{round_number:02d}-decision-{slot}"
            if (prompts/"fit-anchor.json").is_file():
                verified=transition["authoring_audit"]
            else:
                sys.path.insert(0,str(project/"refinement"))
                from step_curriculum import verify_archives
                verified=verify_archives(prompts,name,slot)
            audit=load(prompts/(name+"-audit.json"))
            require(all(audit.get(k)==v for k,v in verified.items()),"Replayed judgment edit audit differs")
        if prompt.get("authoring_protocol") in tuple(f"review_authored_methods_v{i}" for i in range(1,7)):
            bank=load(prompts/"review-methods.json")
            require(prompt["methods_sha256"]==data_digest(bank),"Different review-derived methods")
            evidence={"reviews_sha256":digest(prompts/"reviews.jsonl.gz"),"evidence_sha256":digest(prompts/"review-input.jsonl.gz"),
                      "ready_sha256":digest(prompts/"review-ready.json")}
            if prompt["authoring_protocol"] in ("review_authored_methods_v4","review_authored_methods_v5","review_authored_methods_v6"):
                feedback=prompts/"authoring-feedback.json"
                evidence.update(scenarios_sha256=digest(prompts/"scenarios.json"),editor_feedback_sha256=digest(feedback) if feedback.is_file() else None)
            require(bank["binding"]==evidence,"Method evidence changed")
            if prompt["authoring_protocol"]!="review_authored_methods_v1":
                for topic,entry in bank["topics"].items():
                    accepted=entry["judgments"][-1]
                    require(accepted["verdict"]=="accept" and accepted["result"]==entry["result"]
                            and entry["receipt"].get("response_id") and accepted["receipt"].get("response_id")
                            and all(entry["result"][field] in prompt["system_by_topic"][topic] for field in ("gap","method","boundary")),
                            "General method lacks verified grounding in the active generator")
                    if prompt["authoring_protocol"] in ("review_authored_methods_v4","review_authored_methods_v5","review_authored_methods_v6"):
                        probe=accepted["probe"]
                        require(probe["passed"] and probe["expected"]==probe["actual"] and len(probe["actual"])==2
                                and probe["receipt"].get("response_id"),"Method failed the independent decision checks")
            topics={x["id"]:x["topic"] for x in load(prompts/"scenarios.json")["cases"]}
            ledger=prompts/(f"c{round_number:02d}-decision-{slot}-ledger.jsonl.gz")
            with gzip.open(ledger,"rt",encoding="utf8") as f:edits=list(map(json.loads,f))
            control=prompts/f"c{round_number:02d}-decision-30-ledger.jsonl.gz"
            with gzip.open(control,"rt",encoding="utf8") as f:original={e["id"]:e["result_digest"] for e in map(json.loads,f)}
            require(len(edits)==len(topics) and {e["id"] for e in edits}==set(topics),"Missing written procedures")
            for e in edits:
                topic=topics[e["id"]]
                require(e["authoring_protocol"]==prompt["authoring_protocol"],"Wrong authoring protocol")
                if topic is None and e.get("reason")=="no_verified_topic":continue
                if e.get("reason") in ("method_withheld","procedure_withheld"):
                    require(e["result_digest"]==original[e["id"]] and e["methods_sha256"]==prompt["methods_sha256"] and
                            ((e["reason"]=="method_withheld" and topic in prompt["withheld_topics"]) or
                             (e["reason"]=="procedure_withheld" and e["corrections"] and topic in prompt["system_by_topic"])),
                            "Withheld draft differs from the verified control")
                    continue
                judgment=e["judgments"][-1]
                require(e["topic"]==topic and e["methods_sha256"]==prompt["methods_sha256"] and
                        e["system_sha256"]==data_digest(prompt["system_by_topic"][topic]) and
                        judgment["verdict"]=="accept" and judgment["procedure"]==e["procedure"] and
                        e["receipt"].get("response_id") and judgment["receipt"].get("response_id"),"Unverified written procedure")
    rows = load(source/"data/train.index.json")
    by_id = {r["id"]:r for r in rows}
    order = nested_order(rows)
    require(order == load(run/"data/train-order.json"), "Seeded sampling order changed")
    # 원본 풀에서 만든 후보와 생성 버전에서 만든 후보는 표본의 지문을 서로 다른 기록에서 확인한다.
    version=load(trial/"metrics.json").get("dataset_version","original")
    row_bytes_available=True
    if version!="original":
        match=re.fullmatch(r"c(0[123])-(v[123]|decision-3[0123])",version)
        require(match is not None,"Invalid generated dataset reference")
        lineage=run/"curriculum/prompts"/("cycle-"+match[1])
        if match[2].startswith("decision-"):lineage=lineage/"decision_contrasts_v2"
        audit=load(lineage/(version+"-audit.json"))
        require(load(trial/"curriculum-input.json")["source_sha256"]==audit["messages_sha256"],"Dataset lineage differs")
        if audit.get("protocol") in ("five_candidate_error_review_v1","decision_contrasts_v2"):
            order_file=lineage/(version+"-order.jsonl.gz")
            require(digest(order_file)==audit["order_sha256"],"Generated sample order changed")
            with gzip.open(order_file,"rt",encoding="utf8") as f:order=[json.loads(s)["id"] for s in f]
        receipt=audit["subset_hashes"][str(hp["train_examples"])]
        require(receipt["ids_sha256"]==data_digest(order[:hp["train_examples"]]),"Different selected IDs")
        index_sha=receipt["index_sha256"]
        generated=run/"curriculum/data"/version/"data/train.index.json"
        # 생성 데이터를 이미 정리한 경우에도 학습 문항 선정과 인덱스 지문은 보관 기록으로 대조할 수 있다.
        row_bytes_available=generated.is_file()
        if row_bytes_available: by_id={r["id"]:r for r in load(generated)}
        else: require(load(run/"curriculum/receipts"/(version+"-data.json"))["removed"],"Missing dataset retirement receipt")
    if row_bytes_available:
        selected=[by_id[i] for i in order[:hp["train_examples"]]]
        serialized=(json.dumps(selected,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        rebuilt=hashlib.sha256(serialized).hexdigest()
        if version!="original": require(rebuilt==index_sha,"Generated dataset index changed")
        index_sha=rebuilt
    require(index_sha==config["data"]["splits"]["train"]["index_sha256"],"Training index hash differs")
    bench = run/"provenance/policy1500"
    frozen=load(bench/"manifest.json")
    for name,checksum in frozen["files"].items():
        require(digest(bench/"files"/name)==checksum,"Pinned evaluation input changed")
    canonical=bench/"files/mcp-trajectory-qlora-20261110/evaluation/cases.private.jsonl"
    require(digest(canonical)==CASE_SHA,"Original cases changed")
    with canonical.open(encoding="utf-8") as f:
        cases=list(map(json.loads,f))
    sys.path.insert(0,str(bench/"files/mcp-35b-9000-eval-20261106"))
    from evaluation_core import grade_policy
    proofs=load(trial/"policy1500/summary.json")
    output=trial/"policy1500/episodes.jsonl.gz"
    require(digest(output)==proofs["predictions_sha256"],"Archived episode bytes differ")
    binding=load(trial/"policy1500/binding.json")
    with gzip.open(output,"rt",encoding="utf-8") as f:
        score=aggregate(cases,map(json.loads,f),binding["model"],load(bench/"initial-prompt-sha.json"),grade_policy)
    official = load(trial/"metrics.json")
    require(all(official[k]==v for k,v in score.items()),"Recomputed scores differ")
    sha = load(trial/"fit/adapter-manifest.json")["adapter_model.safetensors"]["sha256"]
    require(sha==official["adapter_sha256"]==proofs["adapter_sha256"]==binding["adapter_sha256"],
            "Predictions belong to another adapter")
    live = trial/"fit/final_adapter/adapter_model.safetensors"
    disposition = "live"
    if (trial/"fit/removal.json").is_file():
        require(load(trial/"fit/removal.json")["weights_sha256"]==sha and not live.exists(),"Invalid deletion receipt")
        disposition = "retired"
    elif not live.exists():
        require(load(folder/"alpha/result.json")["slot"]==slot,"Missing winner")
        live = folder/"alpha/adapter/adapter_model.safetensors"
        disposition = "round_alpha"
    if disposition != "retired":
        require(digest(live)==sha,"Retained adapter bytes differ")
    return {"round":round_number,"slot":slot,"parameters":hp,"train_index_sha256":index_sha,
            "reconstructed_train_episodes":hp["train_examples"] if row_bytes_available else 0,
            "verified_training_ids":hp["train_examples"],"training_rows_available":row_bytes_available,
            "validation_histories_reconstructed":len(cases),
            "outputs_regraded":score["n"],**score,"adapter_sha256":sha,"weight_status":disposition,
            "retrain_performed":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round",type=int)
    parser.add_argument("slot",type=int)
    args = parser.parse_args()
    print(json.dumps(verify(args.round,args.slot),ensure_ascii=False,indent=2))
