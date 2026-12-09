# 호스트에서 상태 파일과 SQLite 진행 기록을 읽는다. 학습 모델을 불러오지 않고도 평가 건수와 직접 실행·OSS 리뷰를 구분할 수 있다.
"""Print live counters without importing the training stack or accessing a GPU."""
import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
run = root / "runs/search-01"


# 아직 생성되지 않은 상태 파일은 빈 객체로 읽어 대기 중인 단계를 표시할 수 있게 한다.
def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# 호스트 PID와 컨테이너 PID를 네임스페이스·NSpid로 대응시키고 실제 cycle.py 명령까지 확인한다.
def controller_alive(status):
    pid = status.get("pid")
    if not pid:
        return False
    namespace = status.get("pid_namespace")
    local = namespace is None or namespace == os.readlink("/proc/self/ns/pid")
    candidates = [Path(f"/proc/{pid}")] if local else Path("/proc").glob("[0-9]*")
    for proc in candidates:
        try:
            if not local:
                if os.readlink(proc / "ns/pid") != namespace:
                    continue
                line = next(v for v in (proc / "status").read_text().splitlines() if v.startswith("NSpid:"))
                if int(line.split()[-1]) != pid:
                    continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if any(arg.endswith(b"refinement/cycle.py") for arg in args) and b"--run" in args:
                return True
        except (OSError, StopIteration):
            continue
    return False


# 완료한 평가, 진행 중인 후보, 주기별 파라미터·CoT 개수와 SQLite의 작업 종류별 완료 건수를 한 번에 집계한다.
def snapshot():
    status = load(run / "status.json")
    config = load(root / "config/experiment.json")
    metrics = [m for p in sorted(run.glob("round-*/trials/*/metrics.json")) if
               (m:=load(p)).get("metric_protocol")==config.get("selection_protocol") and m.get("n")==1500]
    result = {"controller":status, "scheduled":config["rounds"]*config["trials_per_round"],
              "completed":len(metrics), "alphas":len(list(run.glob("round-*/retention.json"))),
              "proposal_counts":{p.name:len(list(p.glob("trials/*/proposal.json"))) for p in sorted(run.glob("round-*"))},
              "server_pid_alive":controller_alive(status),
              "validation_cases":config["validation_cases"],
              "scores":[{k:m[k] for k in ("round","slot","parameters","correct","n","premature",
                                          "strict_correct","by_group")} for m in metrics]}
    design=load(run/"curriculum/design.json")
    # 구 제어기는 실패 상태에서 주기 번호를 지웠다. 실제 제안 기록을 기준으로 진행표를 복원한다.
    cycle=status.get("round") or max((i for i in range(1,4) if
          (run/f"curriculum/prompts/cycle-{i:02d}/parameters.json").is_file()),default=1)
    if design:
        slots=design["candidate_slots"]
        results=[m for m in metrics if m["round"]==cycle]
        result["scheduled"]=design["cycles"]*(design["parameter_trials"]+design["data_trials"])
        result["alphas"]=len(list((run/"curriculum/prompts").glob("cycle-*/decision.json")))
        result["cycle_progress"]={"parameter_fits_scored":sum(m["slot"] not in slots for m in results),
            "parameter_fits_planned":design["parameter_trials"],"cot_fits_scored":sum(m["slot"] in slots for m in results),
            "cot_fits_planned":design["data_trials"],"cycles":design["cycles"]}
        result["proposal_counts"]={f"cycle-{n:02d}":len(load(run/f"curriculum/prompts/cycle-{n:02d}/parameters.json").get("slots",[]))
                                   for n in range(1,design["cycles"]+1)}
        work=run/f"curriculum/staging/cycle-{cycle:02d}/units.sqlite"
        if work.is_file():
            try:
                with sqlite3.connect(work.as_uri()+"?mode=ro",uri=True,timeout=2) as db:
                    # rollout은 학습 진단이다. five_candidate_wrong_review는 다섯 후보의 중복 제거된 검증 오답이다.
                    result["unit_progress"]=dict(db.execute("select kind,count(*) from units group by kind"))
                    automatic=[json.loads(x) for x, in db.execute("select payload from units where kind='structure-cot-auto-audit'")]
                    if automatic:
                        result["oss_publication_review"]={
                            "complete":len(automatic),"changed":sum(x["status"]=="approved" for x in automatic),
                            "original_sufficient":sum(x["status"]=="keep" for x in automatic),
                            "withheld":sum(x["status"]=="withheld" for x in automatic),
                            "review_feedback_sent_to_editor":sum(bool(x["review_history"]) for x in automatic)}
            except sqlite3.Error:
                pass
        inputs=load(run/f"curriculum/prompts/cycle-{cycle:02d}/five-candidate-input.json").get("coverage",{})
        if inputs:
            result["wrong_review"]={"attempts":inputs["wrong_attempts"],"target":inputs["unique_questions"],
                "reviewed":result.get("unit_progress",{}).get("five_candidate_wrong_review",0)}
            ready=load(run/f"curriculum/prompts/cycle-{cycle:02d}/review-ready.json")
            if ready.get("protocol")=="five_candidate_error_review_v1":
                result["wrong_review"].update(reviewed=inputs["unique_questions"],new_per_version=ready["generation_target"])
    activation=load(run/"curriculum/activation-v2.json")
    if activation:
        active=load(run/"curriculum/design-v2.json")
        c=cycle
        folder=run/f"curriculum/prompts/cycle-{c:02d}/decision_contrasts_v2"
        completed=[m for m in metrics if m["slot"] not in (21,22,23)]
        results=[m for m in completed if m["round"]==c]
        result.update(protocol="decision_contrasts_v2" if active else "pending_checkpoint_handoff",
                      scheduled=27,completed=len(completed),historical_scored=len(metrics)-len(completed),
                      alphas=len(list((run/"curriculum/prompts").glob("cycle-*/decision_contrasts_v2/decision.json"))))
        result["cycle_progress"]={"parameter_fits_scored":sum(m["slot"]<21 for m in results),"parameter_fits_planned":5,
              "control_fits_scored":sum(m["slot"]==30 for m in results),"control_fits_planned":1,
              "cot_fits_scored":sum(m["slot"] in (31,32,33) for m in results),"cot_fits_planned":3,"cycles":3}
        coverage=load(folder/"coverage.json")
        ready=(folder/"review-ready.json").is_file()
        result["paired_review"]={"coverage":coverage.get("counts",{}),"target":coverage.get("unique"),
              "reviewed":coverage.get("unique",0) if ready else result.get("unit_progress",{}).get("decision_contrasts_v2",0),"ready":ready}
        full=load(run/"curriculum/generalized-qa-schedule.json")
        targeted=load(run/"curriculum/structure-cot-schedule.json")
        if c in targeted.get("cycles",[]):
            units=result.get("unit_progress",{}); cohort=load(folder/"structure-cot-panel.json")
            error=load(folder/"error-structure.json").get("aggregate",{})
            arms={}
            for s in (30,31,32,33):
                audit=load(folder/f"c{c:02d}-decision-{s}-audit.json");alias=load(folder/f"slot-{s}-reused.json")
                arms[str(s)]={"condition":targeted["conditions"][str(s)],"changed_in_fit":audit.get("actual_changed"),
                              "operations":audit.get("operations",{}),"scored_by_reuse":alias.get("actual_model"),
                              "score":alias.get("correct",next((m["correct"] for m in results if m["slot"]==s),None))}
                exclusion=load(folder/f"slot-{s}-excluded.json")
                if exclusion:arms[str(s)]["excluded"]=exclusion["reason"]
            result["structure_cot"]={"evaluated":error.get("n"),"wrong":error.get("wrong"),
                "selected_originals":len(cohort["cases"]) if "cases" in cohort else None,
                "drafts_before_publication_review":units.get("structure-cot-edit",0),"oss_publication_reviewed":units.get("structure-cot-auto-audit",0),
                "shared_edit_ledger_ready":(folder/"structure-cot-edits.jsonl.gz").is_file(),"arms":arms}
            result["reused_conditions"]=len(list((run/"curriculum/prompts").glob("cycle-*/decision_contrasts_v2/slot-*-reused.json")))
            if c in targeted.get("verified_changes",{}).get("cycles",[]):
                result.pop("oss_publication_review",None)
                result["structure_cot"].pop("oss_publication_reviewed",None)
                result["structure_cot"]["shared_edit_ledger_ready"]=(folder/"cot-100-approved.jsonl.gz").is_file()
                result["approved_cot_replacement"]={"goal":100,
                    "approved_distinct":100 if result["structure_cot"]["shared_edit_ledger_ready"] else units.get("cot-quota-approved-v2",0),
                    "rejected_attempts":sum(n for k,n in units.items() if k.startswith("cot-quota-retry-v1-"))}
            if c in targeted.get("prefix_review",{}).get("cycles",[]):
                published=(folder/"prefix-cot-approved.jsonl.gz").is_file()
                result["structure_cot"]["shared_edit_ledger_ready"]=published
                result["review_based_cot"]={"lessons":len(load(folder/"prefix-cot-review-inputs.json").get("topics",{})),
                    "prior_drafts_reaudited":units.get("prefix-cot-old-audit-v4",0),
                    "historical_drafts":units.get("cot-quota-approved-v2",0)}
                result["approved_cot_replacement"]={"goal":100,"approved_distinct":100 if published else units.get("prefix-cot-approved-v4",0),
                    "rejected_attempts":sum(n for k,n in units.items() if k.startswith("prefix-cot-retry-v4-"))}
                if targeted["prefix_review"].get("review_workflow")=="review_saved_draft_v1":
                    result["saved_cot_review"]={"saved_draft_attempts":units.get("prefix-cot-saved-draft-v1",0),
                        "recorded_plan_decisions":units.get("prefix-cot-saved-audit-v1",0),
                        "recorded_behavior_decisions":units.get("prefix-cot-saved-probe-v1",0),
                        "plan_review_only_retries":sum(n for k,n in units.items() if k.startswith("prefix-cot-recheck-v1-audit-")),
                        "behavior_review_only_retries":sum(n for k,n in units.items() if k.startswith("prefix-cot-recheck-v1-probe-"))}
                prefix="structural_review_to_generator_3shot_v3."
                if (folder/"review-patch-rules.json").is_file() or any(k.startswith(prefix) for k in units):
                    settled=load(folder/"review-patch-selection.json").get("dispositions",{})
                    saved=(folder/"review-patch-decisions.jsonl.gz").is_file()
                    result["structure_cot"]["shared_edit_ledger_ready"]=saved
                    result["review_based_cot"]={"review_instructions":units.get(prefix+"compile_review_scope",0),
                        "instruction_reviews":units.get(prefix+"judge_review_scope",0),
                        "review_to_generator_shots":3,"per_item_writer_shots":0}
                    result["saved_cot_review"]={k:units.get(prefix+"patch_"+k,0) for k in ("writer","audit","probe","clause")}
                    result["approved_cot_replacement"]={"goal":100,"approved_distinct":settled.get("approved",units.get(prefix+"approved",0)),
                        "original_kept":settled.get("keep",units.get(prefix+"keep",0)),
                        "withheld":settled.get("withheld",units.get(prefix+"withheld",0)),"sealed":saved}
        pilot=targeted.get("cot_text",{}).get("same_panel")
        if pilot:
            report=load(run/f"curriculum/prompts/cycle-{pilot['cycle']:02d}/decision_contrasts_v2/cot-text-100/verified.json")
            done=report.get("total",result.get("unit_progress",{}).get("cot-text-same-panel",0) if c==pilot["cycle"] else 0)
            result["same_panel_cot_text"]={"reviewed":done,"target":pilot["count"],"verified":bool(report),
                                           "dispositions":report.get("dispositions",{}),"operations":report.get("operations",{})}
        if c not in targeted.get("cycles",[]) and c in full.get("cycles", []):
            units=result.get("unit_progress", {})
            panel=load(run/f"curriculum/training-panels/cycle-{c:02d}.json")
            arms={}
            for arm in (30,31,32,33):
                version=f"c{c:02d}-decision-{arm}"
                audit=load(folder/(version+"-audit.json"))
                arms[str(arm)]={"approved":audit.get("full_qa_regenerated",units.get("generalized-qa-"+version,0)),
                                "required":full["target"],"training_ready":bool(audit),"applications":audit.get("applications",{})}
            result["full_qa_progress"]={"independent_train_ids":len(panel.get("cases",[])),
                  "generalized_review_ready":(folder/"generalized-review.json").is_file(),"arms":arms}
    if "slot" in status:
        path = run / f"round-{status['round']:02d}/trials/{status['slot']:02d}"
        state = load(path/"fit/status.json")
        result["fit"] = {k:state[k] for k in ("stage","step","total_steps","epoch","loss","eta_sec","updated_utc") if k in state}
        if status["stage"] in ("validating","preparing_policy1500_checkpoint"):
            progress=load(path/"policy1500/pending/progress.json")
            groups=progress.get("groups",{})
            result["validation_progress"]={"scored":progress.get("completed",0),"planned":1500,
                "correct_so_far":sum(groups.get(k,{}).get("evidence_policy_passed",0) for k in ("curated500","generated1000"))}
            job=root/"runtime/policy1500"/f"round-{status['round']:02d}-{status['slot']:02d}"
            if (job/"verified.json").is_file():
                result["evaluation_model"]="checkpoint_verified"
            elif (job/"exports/status.json").is_file():
                result["evaluation_model"]=load(job/"exports/status.json")
    return result


def alpha_snapshot():
    campaign_root=root/"runs/three-shot-cot-100-alpha"
    loop=load(campaign_root/"feedback-cycles/state.json")
    cycle=loop.get("cycle",1)
    folder=campaign_root if cycle==1 else campaign_root/"feedback-cycles"/f"cycle-{cycle:02d}"
    state=load(folder/"status.json")
    source=load(folder/"authoring/alpha-source.json")
    intent=load(folder/"feedback-intent.json")
    slot=loop.get("slot",2 if intent else 1)
    trial=campaign_root/f"round-{cycle:02d}"/"trials"/f"{slot:02d}"
    result={"stage":state.get("stage","not_started"),"updated_utc":state.get("utc"),
            "alpha":{"round":source.get("round"),"slot":source.get("slot"),"errors":source.get("wrong")}}
    if intent:
        result["fit_plan"]={k:intent[k] for k in ("fit_examples","evaluation_only","parameters","parent_sha256")}
    if loop:
        result["campaign"]={k:loop[k] for k in ("cycle","max_cycles","stage","slot","parameters","gate_net","parent","winner") if k in loop}
        if "parameters" in loop:
            result["fit_plan"]={"fit_examples":loop["parameters"]["train_examples"],"evaluation_only":1500,
                                "parameters":loop["parameters"],"parent_sha256":loop["parent"]["sha"]}
    for field in ("reviewed","target","changed","dispositions","feedback_review","approved_by_relation","checked","patterns","reserve_opportunities","n","correct","premature"):
        if field in state:result[field]=state[field]
    if (folder/"authoring/alpha-oss-reviews.jsonl.gz").is_file():result["alpha_error_reviews_completed"]=source["wrong"]
    fit=load(trial/"fit/status.json")
    if fit:result["training"]={k:fit[k] for k in ("stage","step","total_steps","eta_sec") if k in fit}
    score=load(trial/"policy1500/summary.json").get("summary",{})
    pending=trial/"policy1500/pending"
    if score:result["evaluation"]={k:score[k] for k in ("n","correct","premature")}
    elif pending.is_dir():
        metadata={"progress.json","run_config.json","summary.json","fatal.json"}
        result["evaluation"]={"completed":sum(p.name not in metadata for p in pending.glob("*.json")),"target":1500}
    error=load(folder/"failure.json")
    if error and error.get("utc","")>state.get("utc",""):result["failure"]=error.get("error")
    if loop:
        if loop["stage"]=="completed":
            result["stage"]="completed"
        elif state.get("stage") in ("completed",None) or loop.get("utc","")>state.get("utc",""):
            result["stage"]=loop["stage"]
        outer=load(campaign_root/"failure.json")
        if outer.get("utc","")>max(loop.get("utc",""),state.get("utc","")):
            result["failure"]=outer.get("error")
    return result


def recovery_snapshot():
    """새 실험의 교정 승인과 자율 실행 성공을 서로 다른 수치로 보여 준다."""
    folder=root/"runs/alpha-recovery-turn-100"
    state=load(folder/"control.json")
    data={**state,"stage":state.get("stage","not_started")}
    counts=load(folder/"candidate-summary.json")
    if counts:data["candidate_sites"]=counts.get("available_by_stage",{})
    trial=folder/"round-01/trials/01"
    attempts=folder/"mining.sqlite"
    if attempts.is_file():
        with sqlite3.connect(attempts.resolve().as_uri()+"?mode=ro",uri=True) as db:
            tables={k for k, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table,field,label in (("approval","valid","oss"),("autonomous","ok","live")):
                if table in tables:
                    n,ok=db.execute(f"SELECT count(*),coalesce(sum({field}),0) FROM {table}").fetchone()
                    data[label]={"reviewed":n,"accepted":ok}
    choice=load(folder/"selection.json")
    if choice:data["selected"]=choice["counts"]
    fit=load(trial/"fit/status.json")
    if fit:data["training"]={k:fit.get(k) for k in ("stage","step","max_steps") if k in fit}
    panel=trial/"policy1500"
    summary=load(panel/"summary.json").get("summary",{})
    data["evaluation"]=summary or {"finished":len(list((panel/"pending").glob("*.json"))),"target":1500}
    error=load(folder/"last-error.json")
    if error and error.get("time","")>state.get("updated",""):
        data.update(stage="failed",error=error.get("error"))
    return data


def grpo_snapshot(folder=None):
    folder=folder or root/"runs/alpha-process-grpo-100"
    state=load(folder/"control.json") or {"stage":"not_started"}
    summary=[load(x) for x in sorted(folder.glob("round-*/trials/01/rollout-summary.json"))]
    finished=[load(x) for x in sorted(folder.glob("round-*/trials/01/finished.json"))]
    seen=sum(x["paths"] for x in summary)
    if state["stage"]=="sampling" and state["batch"]>len(summary):
        seen+=state["n"]
    data={**state, "rollouts":{"finished":seen,"target":400}, "batches_done":len(finished),
          "active_groups":sum(x["active"] for x in summary), "ties":sum(x["tied"] for x in summary),
          "optimizer_steps":finished[-1]["steps"] if finished else 0}
    if folder.name.startswith("grpo-cycle-"):
        data["rollouts"]={"finished":seen,"minimum":400,"maximum":1600}
        data["deferred"]=sum(len(x["deferred"]) for x in summary)
        data["trained_groups"]=sum(x["active"] for x in finished)
    if state["stage"]=="queued_for_gpu2":
        data["predecessor"]=load(root/"runs/alpha-recovery-turn-100/control.json")
    if state["stage"]=="grpo_training":
        current=load(folder/f"round-{state['batch']:02d}/trials/01/fit/status.json")
        data["training"]=current
        data["optimizer_steps"]=max(data["optimizer_steps"],current.get("step",0))
    archive=next(folder.glob("round-*/trials/01/policy1500/summary.json"),None)
    pending=(x for x in folder.glob("round-*/trials/01/policy1500/pending/*.json")
             if x.stem not in ("run_config","progress","fatal","summary"))
    data["evaluation"]=load(archive)["summary"] if archive else {"finished":sum(1 for _ in pending),"target":1500}
    error=load(folder/"last-error.json")
    if error and error["time"]>state.get("updated",""):
        data.update(stage="failed", error=error["error"])
    return data


def chain_snapshot():
    home=root/"runs/alpha-grpo-retry-10"
    view=load(home/"control.json") or {"stage":"not_started"}
    hist=load(home/"history.json")
    lines=hist.get("cycles",[])
    view.update(completed_cycles=len(lines),target_cycles=10,best_cycle=hist.get("best_cycle"),
                selected_questions=100*len(lines),target_questions=1000,
                trained_questions=sum(v["active"] for v in lines),incumbent_correct=hist.get("correct"),
                results=[{"cycle":v["cycle"],"screened":v["screened"],"steps":v["steps"],"accepted":v["accepted"],
                          "correct":v["all1500"]["correct"][1],"early":v["all1500"]["early"][1],
                          "long_missing":v["long168"]["missing"][1]} for v in lines])
    if view["stage"]=="queued_after_initial_grpo":
        view["initial_grpo"]=grpo_snapshot()
    if view.get("cycle"):
        folder=home/f"grpo-cycle-{view['cycle']:02d}"
        view["current"]=grpo_snapshot(folder)
        selection=load(folder/"selection.json")
        if selection:
            view["cohort"]={k:selection[k] for k in ("screened","errors","controls","by_origin","long","by_cause","by_failure_turn")}
    err=load(home/"last-error.json")
    if err and err["time"]>view.get("updated",""):
        view.update(stage="failed",error=err["error"])
    return view


def decision_snapshot():
    """Show fixed denominators, separate software progress from model scores."""
    folder=root/"runs/alpha-grpo-decision"
    state=load(folder/"control.json") or {"stage":"not_started"}
    view={k:v for k,v in state.items() if k not in ("summary","adapter","alpha")}
    cohort=load(folder/"selection.json")
    if cohort:
        view["training"]={k:cohort.get(k) for k in ("counts","unique_questions","control_strata","earlier_queries")}
    sampling=load(folder/"draws.json")
    if sampling:
        view["rollouts"]={k:v for k,v in sampling.items() if k!="sha256"}
    old=load(folder/"baseline.json")
    rows={}
    if old:
        metrics=old["metrics"]
        rows["A"]={"correct":metrics["all1500"]["correct"][0],"early":metrics["all1500"]["early"][0],
                   "false_done":old["extra"]["false_done"],"missing_7plus":metrics["long168"]["missing"][0]}
    for i,arm in enumerate("BCD",1):
        trial=folder/f"round-{i:02d}/trials/01"
        result=load(trial/"comparison-1500.json")
        if result:
            a=result["comparison"]["all1500"]
            rows[arm]={k:a[k][1] for k in ("correct","early")}
            rows[arm].update(fixed=a["fixed"],regressed=a["regressed"],eligible=result["gate"]["eligible"],
                false_done=result["additional"][1]["false_done"],missing_7plus=result["comparison"]["long168"]["missing"][1])
        elif arm==state.get("arm"):
            fit=load(trial/"fit/status.json")
            view["fit"]={k:v for k,v in fit.items() if k in ("stage","step","done","total","updated")}
            out=trial/"policy1500"
            if state["stage"]=="evaluation_1500":
                pending=out/"pending"
                n=sum(1 for p in pending.glob("*.json") if p.stem not in ("fatal","summary","progress","run_config"))
                view["evaluation"]={"finished":1500 if (out/"summary.json").exists() else n,"target":1500}
    if state["stage"] in ("loading_alpha_for_rollouts","evaluation_1500"):
        tag="round-01-80" if state["stage"]=="loading_alpha_for_rollouts" else f"round-{'BCD'.index(state['arm'])+1:02d}-01"
        job=root/"runtime/policy1500"/folder.name/tag
        try:
            view["export"]=load(job/"exports/status.json")
            view["export_verified"]=(job/"verified.json").is_file()
        except (FileNotFoundError,json.JSONDecodeError):
            pass
    view.update(denominators={"all":1500,"missing_7plus":168},scores=rows)
    err=load(folder/"last-error.json")
    if err and err["time"]>state.get("updated",""):
        view.update(stage="failed",error=err["error"])
    return view


def adaptive_snapshot():
    """학습 원문을 출력하지 않고 주기별 리뷰·교정·비교 상태만 요약한다."""
    base=root/"runs/alpha-adaptive-turn-100"
    cycles=[]
    for folder in sorted(base.glob("cycle-*")):
        state=load(folder/"control.json")
        prompt=load(folder/"teacher/prompt.json")
        latest=load(folder/"next_feedback.json")
        error=load(folder/"last-error.json")
        row={"cycle":folder.name,"stage":state.get("stage","starting")}
        for key in ("seen","failures","verified","reviewed","approved","rejected"):
            if key in state:row[key]=state[key]
        if prompt:
            row["reviewed"]=len(prompt["sample_ids"])
            row["patterns"]=len(prompt["patterns"]["answer"]["patterns"])
            row["edits"]=[e["op"] for e in prompt["editor"]["answer"]["edits"]]
        if latest:
            row.update(stage="completed",alpha_vs_current=latest["alpha_vs_current"]["all1500"],
                       vs_previous=latest["deltas"],label_changes=latest["target_changes"])
        elif error and error.get("time","")>state.get("updated",""):
            row.update(stage="failed",error=error.get("error"))
        cycles.append(row)
    return {"stage":cycles[-1]["stage"] if cycles else "not_started","cycles":cycles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true", help="Emit only changed progress every 45 seconds")
    parser.add_argument("--alpha",action="store_true",help="Show the current alpha-only 3-shot study")
    parser.add_argument("--adaptive",action="store_true",help="Show the train-failure review and editing cycles")
    parser.add_argument("--recovery",action="store_true",help="Show the A/B/C recovery study")
    parser.add_argument("--process-grpo",action="store_true",help="Show GRPO rollouts, usable groups, optimizer steps and evaluation")
    parser.add_argument("--grpo-chain",action="store_true",help="Show the initial job and ten automatic train-error cycles")
    parser.add_argument("--decision-grpo",action="store_true",help="Show the matched alpha, local GRPO, matched stops and KL comparison")
    args=parser.parse_args();follow=args.follow
    last = None
    while True:
        if args.decision_grpo or args.alpha or args.adaptive or args.recovery or args.process_grpo or args.grpo_chain:
            view=decision_snapshot() if args.decision_grpo else chain_snapshot() if args.grpo_chain else grpo_snapshot() if args.process_grpo else recovery_snapshot() if args.recovery else adaptive_snapshot() if args.adaptive else alpha_snapshot()
            if view!=last:print(json.dumps(view,ensure_ascii=False,indent=None if follow else 2),flush=True)
            if not follow or view["stage"] in ("not_started","completed","failed","recovery_complete","insufficient_verified_turns","no_relative_signal") or view.get("failure"):break
            last=view
            time.sleep(45)
            continue
        view = snapshot()
        if not follow:
            print(json.dumps(view, ensure_ascii=False, indent=2))
            break
        ctrl = view["controller"]
        event = {"stage":ctrl.get("stage"),"round":ctrl.get("round"),"slot":ctrl.get("slot"),
                 "completed":view["completed"],"training":view.get("fit",{}),
                 "validation":view.get("validation_progress",{}),"alphas":view["alphas"]}
        if "cycle_progress" in view: event["cycle_progress"]=view["cycle_progress"]
        if "unit_progress" in view: event["unit_progress"]=view["unit_progress"]
        if "wrong_review" in view:event["wrong_review"]=view["wrong_review"]
        if "step_edit_progress" in view:event["step_edit_progress"]=view["step_edit_progress"]
        if "full_qa_progress" in view:event["full_qa_progress"]=view["full_qa_progress"]
        if ctrl.get("error"):
            event["error"] = ctrl["error"]
        if view["scores"]:
            event["scores"] = [{"round":s["round"],"slot":s["slot"],"correct":s["correct"],"n":s["n"]}
                               for s in view["scores"]]
        if event != last:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        if event["stage"] in (None, "completed", "failed"):
            break
        last = event
        time.sleep(45)
