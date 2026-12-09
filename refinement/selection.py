"""주기당 다섯 설정과 네 데이터 조건을 비교하고 결정 영수증이 고정된 뒤 가중치를 회수한다."""
import os
import shutil
from decision_review import PROTOCOL, FOCUS, prepare, revision
from shared import CFG, DESIGN, FIRST, HOME, PROJECT, RUN, dataset, digest, freeze, logdir, read, version_name, workspace, write
from common import params_file, round_dir, trial_dir
from paired import GATE,compare,holm,qualifies
from transition_retry import POLICY as TRANSITION_POLICY, fit_plan, metrics as transition_metrics, previous_regressions

DESIGN_V2={"protocol":PROTOCOL,"cycles":3,"parameter_trials":5,"data_slots":list(FOCUS),
           "contrast_fraction":0.1,"base_fraction":0.9,"data_conditions":list(FOCUS.values()),
           "promotion":GATE,"method_vs_control":"positive net; no practical, early or post-completion regression",
           "validation_cases":1500,"locked_cases":32,"parameter_selection":"highest correct, lowest early, highest strict",
           "minimum_practical_denominator":500,"seed":42}


def receipt(cycle,filename,old,new):
    from cycle import ref
    path=revision(cycle)/(filename+".json")
    # 문항별 기록과 모델 신원은 compare에서 매 프로세스 첫 사용 시 재검증한다.
    groups=compare(old,new)
    freeze(path,dict(reference=ref(old),challenger=ref(new),groups=groups,gate=GATE,qualified=qualifies(groups)))
    return groups


def method_gain(groups):
    a=groups["all1500"]
    return (a["net"]>0 and groups["practical500"]["net"]>=0 and a["early"][1]<=a["early"][0]
            and a["post_complete_cases"][1]<=a["post_complete_cases"][0])


def identical_training(audit, reference, candidates):
    """공통 학습 설정, 실제 토큰, 문항 순서와 인덱스가 모두 같을 때만 이미 채점한 결과를 쓴다."""
    from qa_panel import order_of
    from shared import data_digest
    n=reference["parameters"]["train_examples"]
    for model in candidates:
        if model["parameters"]!=reference["parameters"]:continue
        version=model["dataset_version"]
        if version==reference["dataset_version"]:
            train=read(dataset(version)/"data/READY.json")["splits"]["train"]
            identical=(train["source_sha256"]==audit["messages_sha256"] and train["tokens_sha256"]==audit["tokens_sha256"]
                       and data_digest(order_of(version)[:n])==audit["subset_ids"])
        else:
            other=read(revision(model["round"])/(version+"-audit.json"))
            identical=all(audit[k]==other[k] for k in ("messages_sha256","tokens_sha256","subset_ids"))
        if identical:
            conf=read(trial_dir(round_dir(model["round"]),model["slot"])/"fit/run_config.json")
            if audit["subset_hashes"][str(n)]["index_sha256"]==conf["data"]["splits"]["train"]["index_sha256"]:
                return model
    return None


def finish(c,saved):
    from cycle import ref,retire_model,retire_data,verified_model
    winner=saved["winner"];log=revision(c)
    # 완료된 과거 주기를 다시 읽을 때 이미 다음 주기에서 은퇴한 과거 우승 모델을 재검증하지 않는다.
    complete=log/"retention.json"
    if complete.exists():return
    verified_model(winner)
    for m in saved["tested"]+[saved["previous"]] if saved["previous"] else saved["tested"]:
        if ref(m)!=ref(winner):retire_model(m,winner)
    versions={m["dataset_version"] for m in saved["tested"]}|{saved["parent"]}
    for version in versions:
        if version!=FIRST and (c==3 or version!=winner["dataset_version"]):retire_data(version)
    stage=workspace(c)
    if stage.exists():
        owner={"cycle":c,"run":read(RUN/"identity.json")["id"]}
        if read(stage/"owner.json")!=owner:raise ValueError("Unexpected staging directory owner")
        for m in saved["tested"]:
            if m["slot"] in FOCUS and not (log/(m["dataset_version"]+"-ledger.jsonl.gz")).is_file():
                raise ValueError("Missing authoring ledger")
        if not (log/"reviews.jsonl.gz").is_file() or not shutil.rmtree.avoids_symlink_attacks:
            raise ValueError("Review ledger or safe cleanup unavailable")
        shutil.rmtree(stage)
    freeze(complete,{"winner":ref(winner),"retired_versions":sorted(v for v in versions if v!=FIRST and (c==3 or v!=winner["dataset_version"]))})


def finish_legacy(c,best):
    """완료 또는 진행 도중 이관된 구버전 학습만 마무리한다. 새 대조 실험의 후보 수에 포함하지 않는다."""
    from cycle import fit,ref,retire_data,retire_model,verified_model
    for slot in DESIGN["candidate_slots"]:
        trial=trial_dir(round_dir(c),slot); input_=trial/"curriculum-input.json"
        if not input_.is_file():continue
        record=read(input_);m=fit(c,slot,record["parameters"],record["version"])
        freeze(revision(c)/f"historical-{slot}.json",{"result":m,"use":"historical only","retained_reference":ref(best)})
        verified_model(best);retire_model(m,best);retire_data(record["version"])


def run():
    import contrast_data,locked_panel
    import cot_quota
    from cycle import fit,metrics_of,model_path,publish,ref,retire_data,retire_model,search_cycle,status,verified_model
    os.environ["KTL_DECISION_CONTROLLER"]=PROTOCOL
    CFG["trials_per_round"]=5
    freeze(HOME/"design-v2.json",DESIGN_V2)
    history=[];alphas=[];incumbent=None
    for c in (1,2,3):
        log=revision(c); path=log/"decision.json"
        if path.exists():
            saved=read(path);finish(c,saved);incumbent=saved["winner"];history.extend(saved["tested"])
            alphas.append({"round":c,"adapter":str(model_path(incumbent)),"result":incumbent});continue
        if (logdir(c)/"decision.json").exists():
            raise ValueError("An entire historical cycle was finalized before migration; do not relabel its candidates")
        parent=incumbent["dataset_version"] if incumbent else FIRST
        hp=incumbent["parameters"] if incumbent else params_file(PROJECT/"config/parameters.py")
        start=len(history);best=search_cycle(c,parent,hp,history,alphas)
        reference=best
        previous_evidence=None
        if incumbent:
            receipt(c,"parameter-vs-incumbent",incumbent,best)
            plan=fit_plan(c)
            if (log/"controller-handoff.json").is_file():
                handoff=read(log/"controller-handoff.json")
                freeze(log/"controller-handoff-accepted.json",{"policy":TRANSITION_POLICY,"release_sha256":handoff["release_sha256"]})
            reference=transition_metrics(plan["fit_anchor"])
            verified_model(reference)
            previous_evidence=previous_regressions(c)
        if c==1:
            finish_legacy(c,best)
            anchor=locked_panel.FOLDER/"anchor-model.json"
            freeze(anchor,best); status("sealing_anchor",round=c)
            locked_panel.score_model("anchor",best)
        if not (log/"review-ready.json").exists():
            status("collecting_decision_contrasts",round=c);prepare(c,parent,best,verified_model(best))
        current=reference;control=None;ps={}
        ready=read(log/"review-ready.json")
        has_prior_signal=previous_evidence and any(a["observed"] for a in previous_evidence["arms"])
        from error_structure import enabled, profile, compare_shapes
        local=enabled(c)
        actionable_profile=local and any(v["topic"] in ("premature","empty_branch","identifier","repeat","arguments","dependency")
                                         for v in profile(c)["aggregate"]["targets"])
        same_input_candidates=[reference]
        for slot in FOCUS if ready["actionable"] or has_prior_signal or actionable_profile else ():
            version=version_name(c,slot);trial=trial_dir(round_dir(c),slot)
            if cot_quota.excluded(c,slot):
                if (trial/"metrics.json").exists():raise ValueError("Excluded candidate has active scores")
                if dataset(version).exists():retire_data(version)
                continue
            reused=log/f"slot-{slot}-reused.json"
            if local and reused.is_file():
                old=read(reused);m=transition_metrics(old["actual_model"])
                audit_path=log/(version+"-audit.json")
                if (digest(audit_path)!=old["audit_sha256"] or identical_training(read(audit_path),reference,[m])!=m):
                    raise ValueError("Equivalent condition no longer has identical training inputs")
                if slot==30:control=m
                retire_data(version)
                continue
            if not (trial/"metrics.json").exists():
                status("generating_decision_contrasts",round=c,slot=slot,dataset_version=version)
                contrast_data.generate(c,parent,version,slot,reference)
                if cot_quota.exclude_partial(c,slot,version):
                    retire_data(version)
                    continue
                if local:
                    audit_path=log/(version+"-audit.json")
                    equivalent=identical_training(read(audit_path),reference,same_input_candidates)
                    if equivalent:
                        freeze(reused,{"actual_model":ref(equivalent),"correct":equivalent["correct"],"n":equivalent["n"],
                                       "premature":equivalent["premature"],"audit_sha256":digest(audit_path),
                                       "reason":"identical fitted inputs and configuration"})
                        if slot==30:control=equivalent
                        retire_data(version)
                        continue
            m=fit(c,slot,reference["parameters"],version);history.append(m);publish(history,alphas)
            if local:same_input_candidates.append(m)
            vs_ref=receipt(c,f"slot-{slot}-vs-reference",reference,m)
            if ref(reference)!=ref(best):
                receipt(c,f"slot-{slot}-vs-parameter",best,m)
            eligible=qualifies(vs_ref)
            if local:
                strata=compare_shapes(c,reference,m)["strata"]
                targeted=strata.get("targeted",{"fixed":0,"regressed":0})
                eligible=eligible and strata["calls>=4"]["fixed"]>=strata["calls>=4"]["regressed"] and targeted["fixed"]>targeted["regressed"]
            if slot==30:control=m
            else:
                vs_control=receipt(c,f"slot-{slot}-vs-control",control,m)
                eligible=eligible and method_gain(vs_control)
                ps[str(slot)]=vs_control["all1500"]["exact_mcnemar_p"]
            # 비교 전용 참조·현재 선두 외에 탈락한 생성 가중치는 즉시 회수할 수 있다.
            prev=current
            if eligible and metrics_of(m)<metrics_of(current):current=m
            loser=prev if ref(current)==ref(m) else m
            if loser["slot"] in FOCUS and loser["round"]==c and ref(loser) not in (ref(reference),ref(best)):
                retire_model(loser,current);retire_data(loser["dataset_version"])
        saved=dict(parent=parent,previous=incumbent,parameter_winner=ref(best),winner=current,tested=history[start:],
                   method_p_holm=holm(ps),selection_basis="paired development; independent test unopened")
        freeze(path,saved);finish(c,saved);incumbent=current
        alphas.append({"round":c,"adapter":str(model_path(incumbent)),"result":incumbent});publish(history,alphas)
    verified_model(incumbent)
    freeze(HOME/"champion.json",{"adapter":str(model_path(incumbent)),"metrics":incumbent})
    status("locked_final_test",round=3);locked_panel.publish(incumbent)
    publish(history,alphas);status("completed",round=3,completed=len(history),alpha=str(model_path(incumbent)))

