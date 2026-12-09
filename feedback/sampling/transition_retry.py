"""주기 전환에서 비교 기준, 실제 재학습 설정, 이전 CoT의 회귀 근거를 고정한다."""
from collections import Counter
from functools import lru_cache

from shared import RUN, data_digest, digest, freeze, read
from benchmark1500 import cases
from common import round_dir, trial_dir
from decision_review import CONTRACTS, FOCUS, divergence, revision
from paired import GATE, compact, qualifies, verified_rows


POLICY = "retry_incumbent_cot_v1"


def reload_at_review_checkpoint(cycle):
    """기존 감독 프로세스만 GPU 작업 사이에 같은 PID·같은 잠금으로 새 코드를 읽는다."""
    import os
    import sys
    import zipfile
    import json
    from pathlib import Path
    from shared import CFG, HOME, PROJECT
    controller = PROJECT / "refinement/cycle.py"
    if (cycle not in (2, 3) or getattr(sys.modules.get("selection"), "TRANSITION_POLICY", None) == POLICY
            or Path(getattr(sys.modules["__main__"], "__file__", "")).resolve() != controller
            or os.environ.get("KTL_RUN_CONTAINER") != CFG["docker_container"]
            or os.environ.get("KTL_DECISION_CONTROLLER") != "decision_contrasts_v2"):
        return
    act = read(HOME / "activation-v2.json")
    if act.get("transition_policy") != POLICY:
        return
    if read(HOME / "supervisor.json")["pid"] != os.getpid():
        raise ValueError("Wrong supervising process")
    state = read(RUN / "status.json")
    log = revision(cycle)
    if (state.get("round") != cycle or state["stage"] not in ("reviewing_paired_decisions","generating_decision_contrasts")
            or not (log / "reviews.jsonl.gz").is_file()
            or any((trial_dir(round_dir(cycle),slot) / "curriculum-input.json").exists() for slot in FOCUS)):
        raise ValueError("Controller handoff outside the completed review boundary")
    release = RUN / "provenance" / act["release"]
    if release.parent != RUN / "provenance" or digest(release) != act["release_sha256"]:
        raise ValueError("Controller release changed")
    with zipfile.ZipFile(release) as archive:
        signed = json.loads(archive.read("SHA256.json"))
    for name in ("refinement/cycle.py","refinement/selection.py","refinement/transition_retry.py"):
        if digest(PROJECT/name) != signed[name]:
            raise ValueError("Controller bytes differ from the activated release")
    env = os.environ.copy()
    descriptors = []
    for role, path in (("SUPERVISOR",HOME/"supervisor.lock"),("CONTROLLER",RUN/"controller.lock")):
        found = [int(fd.name) for fd in Path("/proc/self/fd").iterdir() if fd.is_symlink()
                 and os.readlink(fd) == str(path)]
        if len(found) != 1:
            raise ValueError("Ambiguous controller lock owner")
        descriptors.append(found[0])
        env["KTL_TRANSITION_" + role + "_FD"] = str(found[0])
    freeze(log / "controller-handoff.json", {"pid":os.getpid(), "policy":POLICY, "release_sha256":act["release_sha256"]})
    try:
        for fd in descriptors:
            os.set_inheritable(fd, True)
        os.execve(sys.executable, [sys.executable, "-B", "-u", str(controller), "--run"], env)
    finally:
        for fd in descriptors:
            os.set_inheritable(fd, False)


def reference(row):
    return {"round": row["round"], "slot": row["slot"], "sha256": row["adapter_sha256"]}


def metrics(key):
    row = read(trial_dir(round_dir(key["round"]), key["slot"]) / "metrics.json")
    if reference(row) != key or row["n"] != 1500:
        raise ValueError("Unbound transition model or incomplete evaluation")
    return row


def choose(previous, challenger, comparison):
    if (comparison["reference"] != reference(previous) or comparison["challenger"] != reference(challenger)
            or comparison["gate"] != GATE or comparison["groups"]["all1500"]["n"] != 1500
            or comparison["groups"]["practical500"]["n"] != 500
            or comparison["qualified"] != qualifies(comparison["groups"])):
        raise ValueError("Unverified parameter-vs-incumbent decision")
    return (challenger, "promoted_parameters") if comparison["qualified"] else (previous, "retry_incumbent")


def same_comparison(recorded, replayed):
    """문항 수와 전환 수는 정수로 정확히 맞춘다. libm 차이는 파생 통계의 끝자리만 허용한다."""
    import math
    def estimates_match(a,b):
        if a is None or b is None:
            return a is b
        if isinstance(a,list):
            return isinstance(b,list) and len(a)==len(b) and all(estimates_match(x,y) for x,y in zip(a,b))
        return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15)
    floating={"delta_pp","matched_odds","odds_ci95","exact_mcnemar_p"}
    return (recorded.keys()==replayed.keys() and all(
        row.keys()==replayed[g].keys() and all(estimates_match(v,replayed[g][k]) if k in floating
                                                else v==replayed[g][k] for k,v in row.items())
        for g,row in recorded.items()))


def fit_plan(cycle):
    """동일한 승격 판정으로 대조군과 세 실험군의 실제 학습 설정까지 결정한다."""
    if cycle not in (2, 3):
        raise ValueError("No preceding cycle")
    log = revision(cycle)
    previous_path = revision(cycle - 1) / "decision.json"
    gate_path = log / "parameter-vs-incumbent.json"
    previous = read(previous_path)["winner"]
    gate = read(gate_path)
    challenger = metrics(gate["challenger"])
    if (challenger["round"] != cycle or challenger["dataset_version"] != previous["dataset_version"]
            or metrics(reference(previous)) != previous):
        raise ValueError("Transition does not follow the preceding winner")
    anchor, mode = choose(previous, challenger, gate)
    plan = {"policy": POLICY, "cycle": cycle, "mode": mode,
            "retry_of_cycle": cycle - 1 if mode == "retry_incumbent" else None,
            "review_parameter_winner": reference(challenger), "fit_anchor": reference(anchor),
            "parameters": anchor["parameters"], "parent": previous["dataset_version"],
            "previous_decision_sha256": digest(previous_path), "comparison_sha256": digest(gate_path)}
    return freeze(log / "fit-anchor.json", plan)


def fitted_count(cycle):
    if cycle in (2, 3):
        return fit_plan(cycle)["parameters"]["train_examples"]
    return read(revision(cycle) / "review-ready.json")["train_examples"]


def witnessed_pattern(event):
    """같은 상태에서 승자가 실제로 부족한 근거를 확보한 경우만 판단 원칙에 제공한다."""
    if not (event["same_public_state"] and event["peer_progress"]):
        return None
    labels = tuple(sorted(set(event["labels"]) & CONTRACTS.keys()))
    if not labels:
        return None
    return labels, bool(event["prior_empty"]), event["action"] == "stop"


@lru_cache(maxsize=4)
def previous_regressions(cycle, replay=False):
    """동일 문항별 정오 전환을 검증한다. 생성기에 넘기는 값은 고정 분류와 집계뿐이다."""
    plan = fit_plan(cycle)
    if plan["mode"] != "retry_incumbent":
        return None
    last = read(revision(cycle - 1) / "decision.json")
    anchor = metrics(plan["fit_anchor"])
    previous_arms = {r["slot"]: r for r in last["tested"] if r["round"] == cycle-1 and r["slot"] in FOCUS}
    for slot in FOCUS:
        alias=revision(cycle-1)/f"slot-{slot}-reused.json"
        if alias.exists():
            a=read(alias);audit=revision(cycle-1)/f"c{cycle-1:02d}-decision-{slot}-audit.json"
            if slot in previous_arms or digest(audit)!=a["audit_sha256"]:raise ValueError("Invalid reused CoT condition")
            previous_arms[slot]=metrics(a["actual_model"])
    from cot_quota import excluded
    expected_arms = {s for s in FOCUS if not excluded(cycle-1,s)}
    if previous_arms and set(previous_arms) != expected_arms:
        raise ValueError("Incomplete preceding CoT experiment")
    if not previous_arms:
        return None
    archive = revision(cycle) / "previous-cot-regressions.json"
    lineage = {"policy": POLICY, "anchor": reference(anchor),
               "previous_arms": {str(s): reference(m) for s,m in previous_arms.items()},
               "previous_decision_sha256": plan["previous_decision_sha256"]}
    if archive.is_file() and not replay:
        saved = read(archive)
        if (any(saved.get(k) != v for k,v in lineage.items())
                or saved["aggregate_sha256"] != data_digest(saved["aggregate"])):
            raise ValueError("Previous regression archive failed verification")
        return saved["aggregate"]
    def results(m):
        return compact(m["round"], m["slot"], m["adapter_sha256"])
    before = results(anchor)
    control = results(previous_arms[30])
    panel = {v["id"]:v for v in cases()}
    prompts = read(RUN / "provenance/policy1500/initial-prompt-sha.json")
    changes = {}
    for slot, arm in sorted(previous_arms.items()):
        if slot == 30:
            continue
        after = results(arm)
        if set(before) != set(after) or set(after) != set(control):
            raise ValueError("Previous development panels differ")
        losses = {k for k in before if before[k][1] and not after[k][1]}
        changes[slot] = (losses, sum(not before[k][1] and after[k][1] for k in before),
                         sum(control[k][1] and not after[k][1] for k in before),
                         sum(not control[k][1] and after[k][1] for k in before))
    lost_any = set().union(*(v[0] for v in changes.values()))
    witnesses = {k:r for k,r in verified_rows(anchor, panel, prompts) if k in lost_any}
    arms = []
    for slot, (losses, gains, control_losses, control_gains) in changes.items():
        counts = Counter()
        without_witness = 0
        for k, row in verified_rows(previous_arms[slot], panel, prompts):
            if k not in losses:
                continue
            pattern = witnessed_pattern(divergence(panel[k], row, [witnesses[k]]))
            if pattern is None:
                without_witness += 1
            else:
                counts[(*pattern, bool(control[k][1]))] += 1
        if sum(counts.values()) + without_witness != len(losses):
            raise ValueError("Missing previous regression evidence")
        prior_prompt=revision(cycle-1)/f"prompt-{slot}.json"
        settings=read(prior_prompt) if prior_prompt.is_file() else {}
        focus=settings["condition"] if settings.get("authoring_protocol")=="structure_targeted_cot_v1" else FOCUS[slot]
        arms.append({"focus": focus, "fixed_vs_winner": gains, "regressed_vs_winner": len(losses),
                     "fixed_vs_control": control_gains, "regressed_vs_control": control_losses,
                     "without_comparable_step": without_witness,
                     "observed": [{"types": list(labels), "prior_empty": empty, "stopped": stopped,
                                   "control_also_correct": stronger, "count": count}
                                  for (labels, empty, stopped, stronger), count in sorted(counts.items())]})
    evidence = {"unique_regressions": len(lost_any), "arms": arms}
    freeze(archive, {**lineage, "aggregate_sha256": data_digest(evidence), "aggregate": evidence})
    return evidence


if __name__ == "__main__":
    import argparse
    import json
    from paired import compare
    parser=argparse.ArgumentParser()
    parser.add_argument("cycle",type=int,choices=(2,3))
    parser.add_argument("--verify-slot",type=int,choices=tuple(FOCUS))
    args=parser.parse_args()
    log=revision(args.cycle)
    gate=read(log/"parameter-vs-incumbent.json")
    if not same_comparison(gate["groups"], compare(metrics(gate["reference"]), metrics(gate["challenger"]))):
        raise ValueError("Archived winner comparison does not match the 1,500 official outcomes")
    result={"plan":fit_plan(args.cycle),"prior_regressions":previous_regressions(args.cycle,replay=True)}
    if args.verify_slot is not None:
        from qa_regenerate import verify
        from shared import version_name
        result["authoring_audit"]=verify(log,version_name(args.cycle,args.verify_slot),args.verify_slot)
    print(json.dumps(result,ensure_ascii=False))
