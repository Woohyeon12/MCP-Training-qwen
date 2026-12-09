# 우승 어댑터가 학습 분할의 32문항을 직접 푼다. GPU 모델이 호출을 결정하면 CPU 워커가 동결 MCP에서 실행하고 다음 턴에 실제 반환값을
# 보낸다.
"""Replay training questions from their public prefix against the frozen train MCP split."""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from shared import CFG, PROJECT, RUN, SOURCE, dataset, data_digest, digest, put, read, records, units_db, worker_rows, workspace
from rollout_review import VERSION, diagnose

CONTEXT = 32768
WIRE = "ktl-train-rollout"


# 네 가지 호출 구조에서 각각 8개를 고른다. 공통 학습 500건 포함 여부와 원래 길이를 함께 고려해 주기마다 같은 32문항을 쓴다.
def panel_ids():
    """Same 32 IDs across cycles, stratified by graph, fit-pool membership and length."""
    order = read(RUN / "data/train-order.json")
    common_fit = set(order[:min(CFG["values"]["train_examples"])])
    groups = defaultdict(list)
    for row in read(SOURCE / "data/train.index.json"):
        groups[(row["graph_family"], row["id"] in common_fit)].append(row)
    if len(groups) != 8 or any(len(g) < 4 for g in groups.values()):
        raise ValueError("Expected four execution structures in both training-pool strata")
    selected = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda r: (r["length"], r["id"]))
        for i in range(4):
            quartile = rows[i*len(rows)//4:(i+1)*len(rows)//4]
            selected.append(min(quartile, key=lambda r: data_digest(["rollout-v1", 42, r["id"]]))["id"])
    return selected


# 학습 행에서 공개 입력과 기준 도구 호출을 복원한다. 채점에 필요한 목표와 모델이 실제로 읽을 앞부분을 구분한다.
def train_case(row):
    messages = row["messages"]
    first = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prefix = messages[:first]
    if not prefix or prefix[0]["role"] != "system" or any(m["role"] != "user" for m in prefix[1:]) or len(prefix) < 2:
        raise ValueError("Unknown initial training prefix")
    tools = json.loads(prefix[0]["content"].rsplit("[사용 가능한 MCP 도구]", 1)[1])
    plan, trusted, outcomes = {}, set(), []
    positive = set(row["supervised_message_indices"])
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        note = json.loads(msg["content"])
        plan.update((t["id"], t) for t in note.get("plan", []))
        if i in positive:
            trusted.update((e["requirement"], e["call_id"]) for e in note["update"]["evidence"])
        if note["tool_calls"]:
            results = json.loads(messages[i+1]["content"])["results"]
            for rid, call, obs in zip(note["update"]["execute"], note["tool_calls"], results, strict=True):
                if obs["tool"] != call["name"] or obs["arguments"] != call["arguments"]:
                    raise ValueError("Mismatched frozen tool observation")
                outcomes.append((rid, i in positive, obs))
    targets = {}
    # A masked partial batch may have produced a valid result cited by a later supervised turn.
    # 오류로 마스킹한 배치에서 나온 결과는 이후 정상 턴이 그 근거를 실제로 인용했을 때만 기준 호출 복원에 사용한다.
    for rid, supervised, obs in sorted(outcomes, key=lambda x: x[1]):
        if (supervised or (rid, obs["call_id"]) in trusted) and obs["tool"] == plan[rid]["tool"] and "error" not in obs["output"]:
            targets[rid] = {"id": rid, "name": obs["tool"], "arguments": obs["arguments"],
                            "output": obs["output"], "dependencies": plan[rid]["after"]}
    if not targets:
        raise ValueError("No grounded required query for training replay")
    return {"id": row["id"], "dataset": "training_diagnostic", "track": "policy",
            "question": "\n".join(m["content"] for m in prefix if m["role"] == "user"),
            "messages": prefix, "tools": tools, "gold_calls": [targets[k] for k in plan if k in targets],
            "reference_without_call": [k for k in plan if k not in targets]}


# 해시를 확인한 기존 폐루프 평가기를 CPU 워커에 불러와 백엔드 분할을 train으로 지정한다.
def load_engine(output, *, save_episode_files=True):
    # The historical CLI initializes its tokenizer and release modules at import time.
    # This runs only in an isolated CPU process, with the MCP dependencies of the teacher environment.
    from benchmark1500 import EVAL_SHA, ORIGINAL
    script = ORIGINAL / "run_eval.py"
    if digest(script) != EVAL_SHA:
        raise ValueError("Historical closed-loop evaluator changed")
    sys.path.insert(0, str(ORIGINAL))
    spec = importlib.util.spec_from_file_location("ktl_training_replay_engine", script)
    engine = importlib.util.module_from_spec(spec)
    args = sys.argv
    try:
        sys.argv = [str(script), "--model", "train-rollout", "--vllm", "--out", str(output),
                    "--max-new", str(CFG["max_new_tokens"])]
        spec.loader.exec_module(engine)
    finally:
        sys.argv = args
    from policy_decisions import install
    install(engine)
    if not save_episode_files:
        # The caller consumes evaluate()'s return value and commits its own verified ledger.
        engine.save = lambda path, result: None
    engine.backend.SPLIT = "train"
    engine.backend.data.cache_clear()
    return engine


# 학습 문항의 공개 대화로 평가 루프를 실행한다. 실제 관측과 아직 확보하지 못한 항목을 문항 진단으로 반환한다.
def execute(engine, row, generate):
    case = train_case(row)
    # Only the original system/tools, question, actual model decisions and actual MCP replies enter inference.
    engine.prepare_messages = lambda history, tools: [case["messages"][0], *history]
    engine.generate = generate
    original_prompt = engine.prompt_text
    last_prompt = ""
    # 실제로 만든 마지막 프롬프트를 보관해 문맥 제한으로 전송을 못 한 경우에도 입력 길이를 측정한다.
    def prompt(tokenizer, messages):
        nonlocal last_prompt
        last_prompt = original_prompt(tokenizer, messages)
        return last_prompt
    engine.prompt_text = prompt
    try:
        result = engine.evaluate(case)
    finally:
        engine.prompt_text = original_prompt
    blocked = None
    if "context_overflow_no_truncation" in result["flags"]:
        blocked = len(engine.TOK(last_prompt, add_special_tokens=False)["input_ids"])
    report = diagnose(case, result, CONTEXT, CFG["max_new_tokens"], blocked)
    report["reference_without_call"] = case["reference_without_call"]
    return report


# 학습·평가 중복을 검사한 뒤 배정받은 문항을 실행하고, 한 문항이 끝날 때마다 모델·데이터 버전과 함께 저장한다.
def run_worker(args, wire):
    from benchmark1500 import ORIGINAL
    from data import question
    manifest = read(RUN / "provenance/policy1500/manifest.json")
    if any(manifest["overlap_with_training_pool"].values()):
        raise ValueError("Training/evaluation overlap")
    # 한 장 구성에서는 0번 워커가 패널 전체를 맡는다. 기존 결과는 같은 모델·버전인지 확인한 후 건너뛴다.
    ids = set(worker_rows(panel_ids(), args.rank))
    source = dataset(args.version)
    source_order = source / "data/train-order.json"
    fit = set(read(source_order if source_order.is_file() else RUN / "data/train-order.json")[:args.count])
    meta = {r["id"]: r["graph_family"] for r in read(source / "data/train.index.json") if r["id"] in ids}
    # CPU 평가기가 만든 토큰 ID를 GPU 프로세스에 보내며, 반환된 입력 토큰 수도 원래 길이와 대조한다.
    def generate(prompt_ids):
        wire.write(json.dumps({"protocol": WIRE, "input_ids": prompt_ids}) + "\n")
        wire.flush()
        response = json.loads(sys.stdin.readline())
        if response["prompt_tokens"] != len(prompt_ids):
            raise ValueError("Inference prompt tokens changed during transport")
        return response
    with units_db(args.cycle) as db, tempfile.TemporaryDirectory(dir=workspace(args.cycle)) as tmp:
        saved = {i: json.loads(v) for i, v in db.execute("select id,payload from units where kind='rollout'") if i in ids}
        if any(v["adapter_sha256"] != args.sha or v["source_version"] != args.version or v["protocol"] != VERSION for v in saved.values()):
            raise ValueError("Training rollout checkpoint or source changed")
        pending = ids - set(saved)
        if not pending:
            return
        engine = load_engine(Path(tmp))
        # Recheck the selected rows themselves, including recursively edited source versions.
        with (ORIGINAL / "evaluation/cases.private.jsonl").open(encoding="utf-8") as stream:
            forbidden = {question({"messages": [{"role": "user", "content": c["question"]}]}) for c in map(json.loads, stream)}
        for row in records(source):
            key = row["id"]
            if key not in pending:
                continue
            # 평가셋과 겹치는 질문이 발견되면 학습용 직접 실행에 포함하지 않는다.
            if question(row) in forbidden:
                raise ValueError("Evaluation question appeared in training rollout")
            report = execute(engine, row, generate)
            put(db, "rollout", key, {"adapter_sha256": args.sha, "source_version": args.version, "protocol": VERSION,
                "graph_family": meta[key], "seen_in_fit": key in fit, "diagnostic": report})
            pending.remove(key)
        if pending:
            raise ValueError("Incomplete training rollout panel")


# GPU에 올려 둔 NF4+LoRA 모델이 CPU 워커의 토큰 요청에 탐욕적 디코딩으로 답한다. 종료 토큰과 출력 한도도 응답에 남긴다.
def serve_model(model, tokenizer, cycle, version, rank, count, sha):
    """The resident NF4+LoRA model generates; the CPU worker executes real train-split tools."""
    import subprocess
    import torch
    from machine import environment
    args = [CFG["teacher_python"], "-B", "-u", str(PROJECT / "refinement/train_replay.py"),
            "--cycle", str(cycle), "--version", version, "--rank", str(rank), "--count", str(count), "--sha", sha]
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is not None:
        stops.add(tokenizer.eos_token_id)
    if not stops:
        raise ValueError("Adapter tokenizer/model lacks an end token")
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                          env=environment([], "policy-client")) as worker:
        try:
            for line in worker.stdout:
                request = json.loads(line)
                if request["protocol"] != WIRE:
                    raise ValueError("Unknown inference request")
                ids = torch.tensor([request["input_ids"]], device="cuda", dtype=torch.long)
                length = ids.shape[1]
                with torch.inference_mode():
                    # 도구 선택을 예측하는 것은 현재 우승 어댑터다. OSS는 이후 단계에서 이 기록을 검토한다.
                    tokens = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                        use_cache=True, max_new_tokens=CFG["max_new_tokens"], eos_token_id=sorted(stops),
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stops))[0, length:].tolist()
                if not tokens or (tokens[-1] not in stops and len(tokens) < CFG["max_new_tokens"]):
                    raise ValueError("Student generation ended without an observable termination condition")
                reply = {"text": tokenizer.decode(tokens, skip_special_tokens=True), "prompt_tokens": length,
                         "completion_tokens": len(tokens), "finish_reason": "stop" if tokens[-1] in stops else "length"}
                worker.stdin.write(json.dumps(reply) + "\n")
                worker.stdin.flush()
            if worker.wait():
                raise RuntimeError("Training replay worker failed")
        except BaseException:
            if worker.poll() is None:
                worker.terminate()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("cycle", "rank", "count"):
        parser.add_argument("--" + key, type=int, required=True)
    for key in ("version", "sha"):
        parser.add_argument("--" + key, required=True)
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="ascii", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    with channel:
        run_worker(parser.parse_args(), channel)
