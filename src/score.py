# 기존 100문항 단일 행동 진단기다. 고정된 대화 이력 한 곳에서 다음 호출을 비교한다. 현행 1,500문항 폐루프 점수는
# benchmark1500.py에서 계산한다.
"""Score an independently generated next decision at one frozen history per episode."""
import argparse
import json
from pathlib import Path

from common import CFG, data_digest, read, write
from data import DATA, SOURCE


# JSON 객체의 중복 키를 발견하면 모호한 출력을 형식 오류로 처리한다.
def unique_keys(items):
    value = {}
    for k, v in items:
        if k in value:
            raise ValueError("Duplicate JSON key")
        value[k] = v
    return value


# 도구 이름과 인수를 정규화하고 정렬해 같은 턴 내 병렬 호출의 순서 차이를 허용한다.
def call_set(calls):
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be a list")
    values = []
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"name","arguments"}:
            raise ValueError("Invalid tool call")
        if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
            raise ValueError("Invalid tool name or arguments")
        values.append(json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False))
    return sorted(values)


# 완전한 JSON에 담긴 호출을 기준 호출과 비교하고 잘림, 파싱 실패, 빈 호출 조기 종료를 구분한다.
def judge(raw, expected, capped=False):
    try:
        obj = json.loads(raw.strip(), object_pairs_hook=unique_keys)
        calls = call_set(obj["tool_calls"])
    except (ValueError, TypeError, KeyError):
        return {"correct":False, "premature":False, "format_error":True, "capped":capped}
    return {"correct":not capped and calls == call_set(expected),
            "premature":not capped and not calls and bool(expected), "format_error":False, "capped":capped}


# 100개 문항의 ID와 이력 해시를 검산하고 단계별 성공 수와 오류 건수를 합산한다.
def summarize(cases, rows):
    expected = {r["id"]:r for r in cases}
    if len(expected) != CFG["training_monitor_cases"] or len(rows) != len(expected) or {r["id"] for r in rows} != set(expected):
        raise ValueError("Incomplete or duplicate validation denominator")
    total = dict.fromkeys(("correct","premature","format_error","capped"), 0)
    by_stage = {}
    for r in rows:
        case = expected[r["id"]]
        if r["history_sha256"] != case["history_sha256"]:
            raise ValueError("Validation history mismatch")
        scores = judge(r["output"], case["calls"], r["capped"])
        stage = by_stage.setdefault(case["stage"], {"correct":0,"n":0})
        stage["n"] += 1
        stage["correct"] += scores["correct"]
        for k in total:
            total[k] += scores[k]
    return {**total,"n":len(rows), "by_stage":by_stage,
            "call_required":sum(bool(c["calls"]) for c in cases)}


# 지정 어댑터를 NF4로 불러와 고정된 각 이력의 다음 행동을 생성해 원문과 제한 도달 여부를 저장한다.
def generate(args):
    from unsloth import FastModel
    import torch
    from transformers import set_seed
    set_seed(CFG["seed"])
    model, processor = FastModel.from_pretrained(model_name=str(args.adapter), max_seq_length=32768,
                                                dtype=torch.bfloat16, load_in_4bit=True, load_in_16bit=False,
                                                device_map={"":0}, local_files_only=True)
    if not getattr(model, "peft_config", {}) or not getattr(model, "active_adapters", None):
        raise RuntimeError("Expected a loaded LoRA adapter")
    FastModel.for_inference(model)
    model.eval()
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos,int) else set(eos or [])
    ends.add(tok.eos_token_id)
    ends.discard(None)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = read(DATA / "validation.json")
    if args.limit:
        cases = cases[:args.limit]
    with (SOURCE / "delivery/val.messages.jsonl").open(encoding="utf-8") as stream:
        records = {v["id"]:v for v in map(json.loads, stream)}
    jobs = []
    for case in cases[args.rank::args.world]:
        path = args.out / (case["id"] + ".json")
        if path.exists():
            saved = read(path)
            if saved["adapter_sha256"] != args.adapter_sha256 or saved["history_sha256"] != case["history_sha256"]:
                raise RuntimeError("Output belongs to another adapter or history")
            continue
        history = records[case["id"]]["messages"][:case["message_index"]]
        if data_digest(history) != case["history_sha256"]:
            raise ValueError("History digest mismatch")
        prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) + CFG["max_new_tokens"] > 32768:
            raise ValueError("Validation prompt would be truncated")
        jobs.append((case, ids))
    jobs.sort(key=lambda pair:len(pair[1]))
    for i in range(0, len(jobs), args.batch):
        batch = jobs[i:i + args.batch]
        inputs = tok.pad([{"input_ids":ids,"attention_mask":[1]*len(ids)} for _,ids in batch],
                         padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            response = model.generate(**inputs, max_new_tokens=CFG["max_new_tokens"], do_sample=False,
                                      num_beams=1, use_cache=True, synced_gpus=False,
                                      pad_token_id=tok.pad_token_id, eos_token_id=sorted(ends))
        for (case, ids), generated in zip(batch, response, strict=True):
            generated = generated[inputs.input_ids.shape[1]:].tolist()
            stop = next((j for j,t in enumerate(generated) if t in ends), None)
            capped = stop is None and len(generated) >= CFG["max_new_tokens"]
            tokens = generated[:stop] if stop is not None else generated
            raw = tok.decode(tokens, skip_special_tokens=False)
            write(args.out / (case["id"] + ".json"),
                  {"id":case["id"], "history_sha256":case["history_sha256"], "adapter_sha256":args.adapter_sha256,
                   "output":raw, "capped":capped,"input_tokens":len(ids),"generated_tokens":len(tokens),
                   "scores":judge(raw, case["calls"], capped)})
        print(f"Scored {min(i+args.batch,len(jobs))}/{len(jobs)} on worker {args.rank}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--batch", type=int, default=CFG["probe_batch_size"])
    parser.add_argument("--limit", type=int, default=0)
    generate(parser.parse_args())
