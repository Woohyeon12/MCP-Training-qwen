"""선정한 원본 100개 모두 실제 편집·독립 심사를 통과한 뒤에만 학습에 넘긴다."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import cot_text
import editor_feedback
from curriculum import archive
from decision_review import revision
from machine import teacher
from qa_panel import TARGET, stream
from shared import CFG, HOME, data_digest, digest, freeze, put, read, units_db

PROTOCOL = "verified_cot_changes_100_v1"
ACCEPTED = "cot-quota-approved-v2"
LEDGER = "cot-100-approved.jsonl.gz"


def active(cycle):
    path = HOME / "structure-cot-schedule.json"
    settings = read(path).get("verified_changes", {}) if path.is_file() else {}
    return (settings.get("protocol") == PROTOCOL and settings.get("count") == TARGET
            and cycle in settings.get("cycles", []))


def case_rule(base, context):
    return {**base, "quota_review": context}


def verify_case(item, choice, rule, record):
    if (record["status"] != "approved" or not record["edits"] or
            record["source_sha256"] != item["source_sha256"] or
            item["source_sha256"] != choice["source_sha256"]):
        raise ValueError("Only certified changes to the selected original count")
    for proof in (record["receipt"], record["blind_audit"]["receipt"]):
        if proof.get("model") != CFG["teacher_alias"] or not proof.get("response_id"):
            raise ValueError("Missing OSS model identity")
    if record["receipt"]["response_id"] == record["blind_audit"]["receipt"]["response_id"]:
        raise ValueError("Author and judge must be independent calls")
    cot_text.verify_write(item, choice, rule, record)
    editor_feedback.verify_final(item, choice, rule, record)
    if rule["quota_review"].get("scope") != cot_text.PLAN_SCOPE:
        from qa_regenerate import bind_receipt
        confirmation=record["scope_confirmation"]
        wire=editor_feedback.audit_material(item,choice,rule,record)
        verdict=confirmation["verdict"]
        editor_feedback.check_audit(verdict,wire)
        proof=confirmation["receipt"]
        if (verdict["verdict"]!="accept" or proof.get("model")!=CFG["teacher_alias"]
                or not proof.get("response_id") or proof["response_id"] in
                (record["receipt"]["response_id"],record["blind_audit"]["receipt"]["response_id"])):
            raise ValueError("Early edit did not pass the current independent reviewer")
        bind_receipt(proof,editor_feedback.PLAN_AUDIT,wire,verdict)


def checked_panel(spec, items):
    choices = {entry["id"]: entry for entry in spec["cases"]}
    from review_patch import PAIRED
    paired=spec.get("arm_design")==PAIRED
    if ((len(choices)>TARGET if paired else len(choices)!=TARGET) or len(choices)!=len(spec["cases"])
            or list(choices) != [v["id"] for v in items]
            or data_digest(spec["cases"]) != spec["panel_sha256"]):
        raise ValueError("Invalid preselected training cohort or changed order")
    return choices


def generate(cycle, spec, items):
    from local_cot import rules_for
    choices = checked_panel(spec, items)
    log = revision(cycle)
    dest = log / LEDGER
    if dest.is_file():
        existing = stream(dest)
        if len(existing) != TARGET or [v["id"] for v in existing] != list(choices):
            raise ValueError("Incomplete approved CoT ledger")
        return {v["id"]: v for v in existing}
    with units_db(cycle) as db, teacher(log, max_model_len=65536):
        rules = rules_for(cycle, spec, create=True)
        by_id = {item["id"]: item for item in items}
        approved = {key: json.loads(payload) for key, payload in db.execute(
            "SELECT id,payload FROM units WHERE kind=?", (ACCEPTED,))}
        early = {key: json.loads(payload) for key,payload in db.execute(
            "SELECT id,payload FROM units WHERE kind='cot-quota-approved-v1'")}
        if (set(approved) | set(early)) - choices.keys():
            raise ValueError("Foreign source ID in the approved ledger")
        # 같은 ID의 직전 반려 근거를 작성자에게 돌려준다. 포기·무변경은 승인 테이블에 들어가지 않는다.
        history = {key: [] for key in choices}
        attempts = db.execute("SELECT id,payload FROM units WHERE kind LIKE 'cot-quota-retry-v1-%' ORDER BY kind,id")
        for key, payload in attempts:
            record = json.loads(payload)
            if key not in choices or record["source_sha256"] != choices[key]["source_sha256"]:
                raise ValueError("Feedback refers to another original")
            history[key].append(record)
        for key, record in approved.items():
            verify_case(by_id[key], choices[key], case_rule(rules[choices[key]["topic"]], record["quota_review"]), record)

        def work(key):
            choice = choices[key]
            prior = history[key]
            ctx = {"revision": len(prior) + 1, "feedback": prior[-1]["feedback"] if prior else None,
                   "scope":cot_text.PLAN_SCOPE}
            rule = case_rule(rules[choice["topic"]], ctx)
            if key in early and not any(r.get("quota_review",{}).get("scope")==cot_text.PLAN_SCOPE for r in prior):
                # 이전 심사에서 통과한 실제 문구도 동일한 새 기준으로 재심한다.
                draft=early[key]
                checked,feedback=editor_feedback.audited_candidate(by_id[key],choice,rule,draft,0)
                if checked:
                    saved={**draft,"scope_confirmation":checked["blind_audit"]}
                    verify_case(by_id[key],choice,case_rule(rules[choice["topic"]],draft["quota_review"]),saved)
                    return saved
                ctx["feedback"]=feedback["feedback"]
            row = editor_feedback.automatic_edit(by_id[key], choice, rule, writer=cot_text.write)
            if row["status"] == "approved":
                verify_case(by_id[key], choice, rule, row)
            return {**row, "quota_review": ctx}

        while len(approved) < TARGET:
            retry = [k for k in choices if k not in approved and len(history[k]) < 8]
            if not retry:
                raise RuntimeError(f"Only {len(approved)}/{TARGET} verified changes. See per-item OSS feedback; training is blocked.")
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending = {pool.submit(work, k): k for k in retry}
                for task in as_completed(pending):
                    key = pending[task]
                    result = task.result()
                    if result["status"] == "approved":
                        put(db, ACCEPTED, key, result)
                        approved[key] = result
                    else:
                        if result["status"] != "withheld" or not result.get("feedback"):
                            raise ValueError("Unexplained omission in quota authoring")
                        history[key].append(result)
                        put(db, f"cot-quota-retry-v1-{len(history[key]):02d}", key, result)
        archive(dest, ({"id": k, **approved[k]} for k in choices))
    return approved


def excluded(cycle, slot):
    """인증한 감사 기록에 연결된 폐기·표본부족 조건만 비교 대상에서 제외한다."""
    path = revision(cycle) / f"slot-{slot}-excluded.json"
    if not path.is_file():
        return False
    record = read(path)
    audit_path = revision(cycle) / f"c{cycle:02d}-decision-{slot}-audit.json"
    audit = read(audit_path)
    from review_patch import VERSION
    focused = audit.get("editing_protocol") == VERSION
    if (not active(cycle) or slot not in ((31,32,33) if focused else (31,32)) or record["protocol"] != PROTOCOL
            or record["reason"] not in ("withdrawn", "fewer_than_100_changes")
            or audit["actual_changed"] != record["actual_changed"] or record["actual_changed"] >= TARGET
            or digest(audit_path) != record["audit_sha256"]):
        raise ValueError("Unverified candidate exclusion")
    return True


def exclude_partial(cycle, slot, version):
    if slot == 30 or not active(cycle):
        return False
    path = revision(cycle) / (version + "-audit.json")
    audit = read(path)
    from review_patch import PAIRED,VERSION
    focused = audit.get("editing_protocol") == VERSION
    settled = audit.get("case_dispositions_verified") if focused else audit.get("all_edits_approved")
    expected = audit["selected_originals"] if audit.get("arm_design")==PAIRED else TARGET
    if audit.get("quota_protocol") != PROTOCOL or settled != expected or not 0<=settled<=TARGET:
        raise ValueError("A new candidate requires a complete replacement ledger")
    if audit["actual_changed"] == TARGET:
        import reviewed_cot
        if reviewed_cot.active(cycle):
            reviewed_cot.require_training_audit(audit)
        return False
    if (slot == 33 and not focused) or not 0 <= audit["actual_changed"] < TARGET:
        raise ValueError("Combined condition does not contain 100 different edited training cases")
    freeze(revision(cycle) / f"slot-{slot}-excluded.json", {
        "protocol": PROTOCOL, "reason": "fewer_than_100_changes", "actual_changed": audit["actual_changed"],
        "audit_sha256": digest(path)})
    return excluded(cycle, slot)
