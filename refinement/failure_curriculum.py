# 다섯 후보가 같은 검증 문항에서 보인 실패를 한 묶음으로 심사한다.
# 문항 원문·정답·호출 인수는 집계 경계를 넘지 않는다. 학습 생성기는 유형별 통계만 받는다.
import gzip
import json
from collections import Counter, defaultdict

from common import round_dir, trial_dir
from curriculum import STR, archive, obj, parallel_write, request
from experiment import command
from machine import cuda_idle, environment, teacher
from rollout_review import VERSION, archive_completed, summarize
from shared import (CFG, DESIGN, PROJECT, RUN, data_digest, digest, freeze, logdir,
                    read, units_db, workspace)
from train_replay import panel_ids

PROTOCOL = "five_candidate_error_review_v1"
KIND = "five_candidate_wrong_review"
# 후보별 사유·공개 상태의 닫힌 분류표. 평가 텍스트나 식별자가 프롬프트에 실리지 않는다.
TOPICS = {
    "premature": "남은 요구가 있는데 종료",
    "empty_branch": "빈 반환 뒤 다른 요구의 근거 누락",
    "identifier": "관측되지 않은 식별자로 조회",
    "repeat": "같은 조회 반복",
    "dependency": "선행 조회나 후속 상세 누락",
    "arguments": "같은 도구를 호출했지만 조건별 근거 누락",
    "format": "실행 가능한 출력 형식 구성 실패",
    "budget": "입출력 한도 또는 호출 예산 도달",
    "other": "실행 기록으로 특정하기 어려움",
}
REVIEW = """같은 검증 문항을 다섯 후보가 푼 결과 중 실패한 실행만 익명으로 묶었다. succeeded는 나머지 후보 수다.
각 실패의 관측 신호와 반복 빈도를 보고 이 문항에서 일반화할 주된 오류 하나를 offered에서 선택하라.
빈 결과 직후의 조기 종료, 식별자 미관측, 같은 도구의 인수 차이 등을 관측한 경우 구체적인 유형을 우선한다.
모델의 숨은 동기를 추정하지 않는다. 예산이나 모호한 근거뿐이면 budget 또는 other를 고른다."""
GENERALIZE = """여러 후보의 오답 리뷰를 유형별로 집계했다. 시험 문항을 재구성하지 말고 새 학습용 MCP 사례의
재사용 가능한 판단 규칙 하나를 한국어로 작성하라. 관측 가능한 조건, 그 조건에서 할 행동, 종료 전 확인할 근거를
한두 문장으로 적는다. 구체적인 기관·날짜·식별자·수치 예시는 넣지 않는다."""


# 문자열·인수·반환값을 복사하지 않고 유한한 사건 코드와 횟수만 남긴다.
def signals(row):
    end = row["termination"]
    kind = end["kind"]
    flags = end["flags"]
    missing = row["missing"]
    topics = set()
    if row["premature"]:
        topics.add("premature")
    if row["premature"] and "previous_batch_included_empty_result" in end["observed_signals"]:
        topics.add("empty_branch")
    if any(f.startswith("unobserved_identifier") for f in flags):
        topics.add("identifier")
    if "repeated_call_loop" in flags:
        topics.add("repeat")
    if any(m["unmet_dependencies"] for m in missing):
        topics.add("dependency")
    if any(m["observed_pattern"] == "same_tool_without_required_evidence" for m in missing):
        topics.add("arguments")
    if "parse_failure" in kind and not row["context"]["output_limit_turns"]:
        topics.add("format")
    limited = bool(row["context"]["blocked_turn"] or row["context"]["output_limit_turns"] or "call_budget" in flags)
    if limited:
        topics.add("budget")
    # 이미 한도에 막힌 실행만으로 학습 가능한 의미 오류를 단정하지 않는다.
    if limited and not (row["premature"] or {"identifier", "repeat"} & topics):
        topics = {"budget"}
    peak=max((x.get("input") or 0 for x in row["context"]["turns"]),default=0)
    return {"observed": sorted(topics or {"other"}), "missing_count": len(missing),
            "ready_missing": len(row["first_ready_missing"]), "completed_calls": len(row["observed_calls"]),
            "declared_no_remaining": "declared_no_remaining_requirements" in end["observed_signals"],
            "peak_input_band": "unknown" if not peak else "under_4k" if peak<4096 else "4k_to_8k" if peak<8192 else "over_8k",
            "output_limit":bool(row["context"]["output_limit_turns"]),"input_blocked":bool(row["context"]["blocked_turn"])}


# 다섯 점수표와 오답 아카이브를 대조하고 동일 ID를 한 번만 심사한다.
def collect(cycle):
    from benchmark1500 import cases
    slots = read(logdir(cycle) / "parameters.json")["slots"]
    if len(set(slots)) != 5 or len(slots) != 5:
        raise ValueError("Five parameter candidates required")
    allowed = {r["id"] for r in cases()}
    groups = defaultdict(list)
    files = {}
    for slot in slots:
        trial = trial_dir(round_dir(cycle), slot)
        m = read(trial / "metrics.json")
        path = trial / "policy1500/wrong-review.jsonl.gz"
        seen = set()
        with gzip.open(path, "rt", encoding="utf8") as inp:
            for line in inp:
                row = json.loads(line)
                key = row["id"]
                if key not in allowed or key in seen or row["success"]:
                    raise ValueError("Wrong-review coverage or identity mismatch")
                seen.add(key)
                groups[key].append(signals(row))
        if (m["round"], m["slot"], m["n"], m["n"] - m["correct"]) != (cycle, slot, 1500, len(seen)):
            raise ValueError("Wrong-review archive differs from the official five-way comparison")
        files[str(slot)] = {"incorrect": len(seen), "archive_sha256": digest(path)}
    bundles = [{"id": data_digest([PROTOCOL, cycle, key]), "attempts": value, "succeeded": 5-len(value),
                "offered": sorted({s for item in value for s in item["observed"]})} for key,value in sorted(groups.items())]
    return bundles, {"files": files, "wrong_attempts": sum(len(v) for v in groups.values()),
                     "unique_questions": len(groups), "failed_candidate_counts": dict(Counter(map(len,groups.values())))}


# 32개 학습 문항은 별도 실행 점검이다. 이 결과를 검증 문항 오답 수나 OSS 리뷰 분모에 더하지 않는다.
def training_diagnostic(cycle, parent, best, adapter):
    ids = set(panel_ids())
    with units_db(cycle) as db:
        known = dict(db.execute("select id,payload from units where kind='rollout'"))
    if set(known) - ids:
        raise ValueError("Unexpected training diagnostic IDs")
    if set(known) != ids:
        cuda_idle(CFG["gpu_indices"])
        for rank, uid in enumerate(CFG["gpu_uuids"]):
            argv = [CFG["train_python"], "-B", "-u", str(PROJECT/"refinement/units.py"), "probe",
                    "--rollout-only", "--cycle", str(cycle), "--version", parent, "--adapter", str(adapter),
                    "--sha", best["adapter_sha256"], "--rank", str(rank), "--count", str(best["parameters"]["train_examples"])]
            if command(argv, workspace(cycle), environment([uid], "train"), logdir(cycle)/f"measure-{rank}.log").wait():
                raise RuntimeError("Training diagnostic failed")
    with units_db(cycle) as db:
        known = {k:json.loads(v) for k,v in db.execute("select id,payload from units where kind='rollout'")}
    if set(known)!=ids or any((v["adapter_sha256"],v["source_version"],v["protocol"]) !=
                             (best["adapter_sha256"],parent,VERSION) for v in known.values()):
        raise ValueError("Unverified 32-item training diagnostic")
    archive(logdir(cycle)/"training-rollouts.jsonl.gz",(known[k] for k in sorted(known)))
    freeze(logdir(cycle)/"training-rollouts-summary.json",summarize(v["diagnostic"] for v in known.values()))


# 심사 결과에서 실제 관측된 유형만 허용한다. 생성기에 넘기는 내용에는 개별 오답이 없다.
def review_question(bundle):
    offered = bundle["offered"]
    schema = obj({"primary":{"type":"string","enum":offered}})
    def check(answer):
        if set(answer)!={"primary"} or answer["primary"] not in offered:
            raise ValueError("Select an observed label")
    payload = {"attempts":bundle["attempts"], "succeeded":bundle["succeeded"],
               "offered":{k:TOPICS[k] for k in offered}}
    answer,receipt = request(REVIEW,payload,"classify_candidate_errors",schema,check,int(bundle["id"][:7],16))
    return {"primary":answer["primary"],"input":payload,"receipt":receipt}


# 모두 끝난 문항 리뷰에서 반복 유형을 추출한다. 예산·미확정 항목은 개선 통계에 남기고 학습 라벨에서는 제외한다.
def prepare(cycle,parent,best,adapter):
    from cycle import status
    log=logdir(cycle); stage=workspace(cycle)
    stage.mkdir(parents=True,exist_ok=True)
    freeze(stage/"owner.json",{"cycle":cycle,"run":read(RUN/"identity.json")["id"]})
    archive_completed(strict=False)
    bundles,coverage=collect(cycle)
    freeze(log/"five-candidate-input.json",{"protocol":PROTOCOL,"review_system":REVIEW,"coverage":coverage,
           "input_sha256":data_digest(bundles),"score_use":"development and candidate selection"})
    training_diagnostic(cycle,parent,best,adapter)
    status("reviewing_five_candidate_errors",round=cycle,wrong_attempts=coverage["wrong_attempts"],
           review_target=len(bundles),dataset_version=parent)
    with units_db(cycle) as db:
        if bundles:
            with teacher(log):
                parallel_write(db,KIND,bundles,review_question)
        reviewed = {i:json.loads(v) for i,v in db.execute("select id,payload from units where kind=?",(KIND,))}
    if set(reviewed)!={b["id"] for b in bundles}: raise ValueError("Incomplete five-candidate review")
    archive(log/"candidate-error-reviews.jsonl.gz",({"id":k,**reviewed[k]} for k in sorted(reviewed)))
    counts=Counter(v["primary"] for v in reviewed.values())
    actionable=[k for k in sorted(counts) if k not in ("budget","other")]
    lessons={}
    if actionable:
        with teacher(log):
            for topic in actionable:
                target=log/("lesson-"+topic+".json")
                if not target.is_file():
                    def check(value):
                        if set(value)!={"rule"} or not isinstance(value["rule"],str) or not 8<=len(value["rule"].strip())<=300:
                            raise ValueError("Provide one reusable Korean rule")
                    inputs=[b for b in bundles if reviewed[b["id"]]["primary"]==topic]
                    aggregate={"topic":topic,"meaning":TOPICS[topic],"unique_questions":len(inputs),
                               "failed_candidates_histogram":dict(Counter(len(b["attempts"]) for b in inputs)),
                               "cooccurring_signals":dict(Counter(s for b in inputs for a in b["attempts"] for s in a["observed"])),
                               "peak_input_bands":dict(Counter(a["peak_input_band"] for b in inputs for a in b["attempts"]))}
                    answer,receipt=request(GENERALIZE,aggregate,
                         "generalize_mcp_failure",obj({"rule":STR}),check,int(data_digest([cycle,topic])[:7],16))
                    freeze(target,{"topic":topic,"input":aggregate,"generalization_system":GENERALIZE,"rule":answer["rule"],"receipt":receipt})
                lessons[topic]=read(target)["rule"]
            from targeted_examples import AUTHOR
            for slot,focus in zip(DESIGN["candidate_slots"],DESIGN["variants"],strict=True):
                target=log/f"prompt-{slot}.json"
                if target.is_file():continue
                input_={"focus":focus,"general_rules":lessons,"category_counts":dict(counts)}
                if cycle>1:
                    prior=read(logdir(cycle-1)/"decision.json")
                    input_["previous_winner"]={"dataset":prior["winner"]["dataset_version"],"correct":prior["winner"]["correct"]}
                def check_focus(v):
                    if set(v)!={"instruction"} or not isinstance(v["instruction"],str) or not 8<=len(v["instruction"].strip())<=500:
                        raise ValueError("Return a concise generation instruction")
                instruction,receipt=request(GENERALIZE,input_,"design_generation_focus",obj({"instruction":STR}),check_focus,cycle*100+slot)
                freeze(target,{"protocol":PROTOCOL,"system":AUTHOR+"\n"+focus+"\n"+instruction["instruction"],
                       "focus":focus,"input":input_,"rule_author_prompt":GENERALIZE,"receipt":receipt})
    n=best["parameters"]["train_examples"]
    freeze(log/"review-ready.json",{"protocol":PROTOCOL,"coverage":coverage,"categories":dict(counts),
           "lessons":lessons,"actionable":bool(lessons),"generation_target":max(1,n//10) if lessons else 0,
           "train_examples":n,"training_rollouts":len(panel_ids()),"parent":parent,"adapter_sha256":best["adapter_sha256"]})


# 생성기에는 일반화한 규칙만 넘긴다. 실제 학습 분할의 호출·결과를 조합하고 별도 CPU 프로세스에서 재실행한다.
def generate(cycle,parent,version,slot,best):
    from targeted_examples import generate_version
    generate_version(cycle,parent,version,slot,best)
