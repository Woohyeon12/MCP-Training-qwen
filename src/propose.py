# GPT-OSS가 호출할 파라미터 편집 도구를 정의한다. 허용 목록에서 고른 한 값만 바뀐 후보 파일과 변경 사유를 남긴다.
"""GPT-OSS actually calls a restricted source-editing tool once per trial."""
import difflib
import json
from collections import Counter

from common import CFG, FIELDS, atomic_text, data_digest, params_file, params_text, read, trial_dir, utc, write
from machine import api, teacher

TOOL = {"type": "function", "function": {
    "name": "edit_training_parameter",
    "description": "Replace one numeric assignment in this trial's isolated Python configuration.",
    "parameters": {"type": "object", "properties": {
        "field": {"type": "string", "enum": list(FIELDS)}, "value": {"type": "number"},
        "rationale": {"type": "string", "description": "Brief experimental hypothesis for this particular change."}},
        "required": ["field", "value", "rationale"], "additionalProperties": False}}}
SYSTEM = ("You design controlled experiments for a Qwen3.5-35B-A3B NF4 QLoRA MCP agent. "
          "Make exactly one edit_training_parameter tool call. Every trial trains a fresh adapter on the same "
          "frozen base, seed 42, effective batch 8 and nested stratified dataset. Every edit must change exactly "
          "one parameter relative to the CURRENT round anchor. Maximize closed-loop MCP evidence-policy successes "
          "out of 1500 fixed episodes (400 practical lookup, 100 behavior tool proxy, 1000 generated). On ties "
          "minimize premature finishes, then maximize strict execution successes, then use earlier slot. "
          "Treat one-question differences cautiously. Use actual prior-round "
          "measurements if supplied. Use already scheduled trials only for coverage, not as completed results. "
          "Balance exploration of the three axes. Prefer economical settings when evidence is inconclusive. "
          "Choose only a field and value currently offered. Do not predict or invent measured scores.")


# 세 파라미터를 고정 순서의 튜플로 만들어 이미 실험한 조합을 찾는다.
def identity(values):
    return tuple(values[k] for k in FIELDS)


# 과거 조합과 이번 주기의 중복 제안을 제외한다. 남은 후보 수를 보고 아직 다루지 않은 파라미터의 선택지를 확보한다.
def options(anchor, history, entries, slots_left):
    used = {identity(e["parameters"]) for e in [*history, *entries]}
    available = {key: [v for v in CFG["values"][key]
                       if v != anchor[key] and identity(dict(anchor, **{key:v})) not in used]
                 for key in FIELDS}
    available = {key: vals for key, vals in available.items() if vals}
    counts = Counter(e["field"] for e in entries)
    missing = [k for k in available if not counts[k]]
    if slots_left <= len(missing):
        return {k: available[k] for k in missing}
    # Spread ten runs over all axes while giving the teacher discretion over allocations.
    preferred = {k: vals for k, vals in available.items() if counts[k] < 4}
    return preferred or available


# 도구 인수와 제안값을 검사하고 공통 기준 설정의 복사본에서 선택된 필드 하나만 바꾼다.
def apply_edit(anchor, arguments, available):
    if set(arguments) != {"field", "value", "rationale"}:
        raise ValueError("Tool accepts field, value, rationale")
    field, number = arguments["field"], arguments["value"]
    if field not in available or type(number) not in (int, float) or number not in available[field]:
        raise ValueError("Unavailable or repeated edit")
    if not isinstance(arguments["rationale"], str) or not arguments["rationale"].strip():
        raise ValueError("Missing experiment rationale")
    value = next(v for v in available[field] if v == number)
    return dict(anchor, **{field:value})


# 재개할 때 저장된 도구 호출을 다시 적용해 설정, 후보 번호, 피드백 해시가 실제 파일과 같은지 확인한다.
def verify_entry(entry, anchor, allowed, folder, experiment, slot):
    params = apply_edit(anchor, entry["tool_call"], allowed)
    if (entry["parameters"] != params or entry["field"] != entry["tool_call"]["field"]
        or entry["feedback_sha256"] != experiment or entry["slot"] != slot):
        raise RuntimeError("An existing proposal is incompatible with the frozen experiment")
    source = folder / "parameters.py"
    if params_file(source) != params or params_text(params) != source.read_text(encoding="utf-8"):
        raise RuntimeError("Trial source and accepted tool call differ")


# 이전 주기 결과와 허용값을 OSS에 전달해 후보를 먼저 확정한다. 응답 식별자, 변경 파일, 기준값 대비 차이를 함께 보관한다.
def propose_round(folder, anchor, history):
    log = folder / "proposal"
    # 이전 주기의 성적이 다음 후보 제안에 들어가는 지점이다. 같은 주기에서 이미 고른 설정은 중복 방지에 쓰인다.
    feedback = {"anchor":anchor, "previous_trials":history,
                "selection":["max policy successes/1500", "min premature finishes/1500",
                             "max strict execution successes/1500","earlier slot"]}
    if not history and folder.name=="round-01" and (log/"accepted.json").is_file() and (log/"feedback.json").is_file():
        legacy={"anchor":anchor,"previous_trials":[],
                "selection":["max correct/100","min premature","min val_loss","earlier slot"]}
        if read(log/"feedback.json")==legacy and len(read(log/"accepted.json")["trials"])==CFG["trials_per_round"]:
            feedback=legacy  # Preserve the original ten independent edits, which used no measured scores.
    feedback_sha = data_digest(feedback)
    if (log / "feedback.json").exists() and read(log / "feedback.json") != feedback:
        raise RuntimeError("Frozen proposal feedback changed on resume")
    write(log / "feedback.json", feedback)
    n = CFG["trials_per_round"]
    entries = []
    for slot in range(1, n + 1):
        path = trial_dir(folder, slot)
        if not (path / "proposal.json").exists():
            break
        entry = read(path / "proposal.json")
        verify_entry(entry, anchor, options(anchor, history, entries, n - slot + 1),
                     path, feedback_sha, slot)
        entries.append(entry)
    if len(entries) < n:
        with teacher(log):
            for slot in range(len(entries) + 1, n + 1):
                # 사용 가능한 값 목록을 후보마다 다시 계산해 직전 제안과 동일한 조합을 차단한다.
                path = trial_dir(folder, slot)
                allowed = options(anchor, history, entries, n - slot + 1)
                if not allowed:
                    raise ValueError("All one-factor settings exhausted")
                request = {**feedback, "slot":slot, "round_size":n, "allowed_edits":allowed,
                           "scheduled_this_round":[{"field":e["field"], "parameters":e["parameters"]} for e in entries]}
                messages = [{"role":"system","content":SYSTEM},
                            {"role":"user","content":json.dumps(request, ensure_ascii=False, separators=(",",":"))}]
                write(path / "request.json", {"model":CFG["teacher_alias"],"messages":messages,"tool":TOOL})
                attempts = []
                for attempt in range(4):
                    payload = {"model":CFG["teacher_alias"], "messages":messages, "tools":[TOOL],
                               "tool_choice":"auto", "temperature":0.35, "max_tokens":1600,
                               "reasoning_effort":"low", "seed":CFG["seed"] + slot + 100 * attempt}
                    try:
                        response = api("chat/completions", payload, timeout=240)
                        choice = response["choices"][0]
                        calls = choice["message"].get("tool_calls") or []
                        if choice["finish_reason"] == "length" or len(calls) != 1:
                            raise ValueError("Expected one complete native tool call")
                        fn = calls[0]["function"]
                        if fn["name"] != TOOL["function"]["name"]:
                            raise ValueError("Unrecognized editing tool")
                        args = json.loads(fn["arguments"])
                        params = apply_edit(anchor, args, allowed)
                        break
                    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                        attempts.append(str(exc))
                        messages.append({"role":"user","content":f"Previous call rejected ({exc}). Use one offered edit."})
                else:
                    write(path / "proposal_failure.json", {"errors":attempts})
                    raise RuntimeError(f"GPT-OSS produced no accepted edit for slot {slot}: {attempts}")
                source = params_text(params)
                atomic_text(path / "parameters.py", source)
                # diff의 기준은 매번 그 주기의 공통 설정이다.
                delta = difflib.unified_diff(params_text(anchor).splitlines(True), source.splitlines(True),
                                             fromfile="round-anchor/parameters.py", tofile="trial/parameters.py")
                atomic_text(path / "change.diff", "".join(delta))
                entry = {"slot":slot,"field":args["field"],"parameters":params,"tool_call":args,
                         "provider_model":response["model"],"response_id":response["id"],"usage":response["usage"],
                         "attempts":attempt + 1,"rejections":attempts,"feedback_sha256":feedback_sha,"utc":utc()}
                verify_entry(entry, anchor, allowed, path, feedback_sha, slot)
                write(path / "proposal.json", entry)
                entries.append(entry)
                print(f"OSS edit {slot}/{n}: {params}", flush=True)
    write(log / "accepted.json", {"count":len(entries),"feedback_sha256":feedback_sha,"trials":entries})
    return entries
