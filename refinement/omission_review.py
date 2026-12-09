"""Trace an unrecovered MCP requirement to the first public decision at which it was missed."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, RUN, data_digest, digest, read
from curriculum import archive
from qa_panel import stream
from shared import freeze


LEGACY = ROOT / "runs/three-shot-cot-100-alpha"
BASE = ROOT / "runs/search-01"
PROTOCOL = "first_unrecovered_mcp_requirement_v1"


def public_note(decision):
    text = (decision.get("raw") or decision.get("text") or "").strip()
    if text.startswith(chr(96) * 3):
        text = text.split("\n", 1)[-1].rsplit(chr(96) * 3, 1)[0]
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def initial_coverage(case, row):
    initial = {o["id"] for o in case.get("initial_observations", [])}
    return {m["gold_id"] for m in row["equivalence_audit"] if m["actual_id"] in initial}


def sources():
    """Bind alpha, the last completed challenger, the normalized grader and the original prompts."""
    from benchmark1500 import CASE_SHA
    from policy_decisions import regrade
    from score_replay import inputs, rescore_trial
    alpha = read(LEGACY / "authoring/alpha-source.json")
    cycles = sorted((LEGACY / "feedback-cycles").glob("cycle-*/decision.json"))
    decision = read(cycles[-1])
    if decision["winner"]["sha"] != alpha["adapter_sha256"]:
        raise ValueError("The designated incumbent is no longer the recorded champion")
    panel, prompts, parser, grade = inputs()
    refs = {"alpha": Path(alpha["trial"]), "challenger": Path(decision["feedback_source"]["trial"])}
    paired = read(refs["challenger"] / "comparison.json")
    if paired["original_adapter"] != alpha["adapter_sha256"] or paired["new_adapter"] != decision["feedback_source"]["sha"]:
        raise ValueError("Unmatched comparison source")
    indexed = {}
    for name, trial in refs.items():
        source = trial / "policy1500"
        proof = rescore_trial(source)
        expected = paired["baseline_predictions" if name == "alpha" else "new_predictions"]
        if proof["predictions_sha256"] != expected or proof["corrected"]["cases_sha256"] != CASE_SHA:
            raise ValueError("Unbound evaluation predictions")
        index = {}
        for case, row in zip(panel, stream(source / "episodes.jsonl.gz"), strict=True):
            uid = case["id"]
            if row["id"] != uid or row["decisions"][0]["prompt_sha256"] != prompts[uid]:
                raise ValueError("Inputs differ between the two models")
            index[uid] = regrade(case, row, parser, grade)[0]
        if len(index) != 1500 or sum(v["policy_success"] for v in index.values()) != proof["corrected"]["correct"]:
            raise ValueError("Incomplete paired results")
        indexed[name] = index
    return alpha, panel, indexed, paired


def first_actionable(engine, case, row, turn, candidates):
    """Replay the failed public prefix and probe only dependency-ready missing requirements.

    Originals that are unreachable after an upstream failure remain confirmed omissions.
    Unexecutable values and unsupported interfaces never receive an invented action turn.
    """
    if not candidates or case.get("private_interface"):
        return set()
    batch = [{"name": g["name"], "arguments": g["arguments"]} for g in candidates]
    prior = row["decisions"]
    pos = 0
    def generate(ids):
        nonlocal pos
        pos += 1
        if pos < turn:
            return {k: prior[pos-1][k] for k in ("text","finish_reason","prompt_tokens","completion_tokens")}
        text = json.dumps({"tool_calls": batch if pos == turn else []}, ensure_ascii=False)
        return {"text": text, "finish_reason": "stop", "prompt_tokens": len(ids), "completion_tokens": len(engine.TOK(text, add_special_tokens=False)["input_ids"])}
    old = engine.generate
    try:
        engine.generate = generate
        trace = engine.evaluate(case)
    finally:
        engine.generate = old
    ds = trace["decisions"]
    if len(ds) < turn or any(ds[n]["prompt_sha256"] != prior[n]["prompt_sha256"] for n in range(turn)):
        return set()
    observed = {a["id"] for a in trace["actual_calls"] if int(a["id"].split("_")[1]) == turn-1}
    return {m["gold_id"] for m in trace["equivalence_audit"] if m["actual_id"] in observed}


def review_episode(case, row, peer, probe, prior_diagnosis):
    from decision_review import timeline
    gold = {g["id"]: g for g in case["gold_calls"]}
    missing = set(row["missing_gold_ids"])
    notes = [public_note(d) for d in row["decisions"]]
    if not notes:
        raise ValueError("No recorded decision for a scored omission")
    plan = notes[0].get("plan")
    named = defaultdict(list)
    readable = bool(isinstance(plan, list) and plan and not case.get("private_interface")
                    and all(isinstance(v,dict) and isinstance(v.get("tool"),str) and isinstance(v.get("id"),str) for v in plan))
    if readable:
        for item in plan:
            named[item["tool"]].append(item["id"])
    counts = Counter(g["name"] for g in gold.values())
    events = {}
    for rid in sorted(missing):
        tool = gold[rid]["name"]
        plan_missing = readable and tool not in named
        identifiers = named.get(tool, [])
        unique = identifiers[0] if len(identifiers) == 1 and counts[tool] == 1 else None
        false_done = next((n for n,note in enumerate(notes,1) if unique and unique in note.get("update",{}).get("done",[])), None)
        events[rid] = {"requirement":rid,"tool":tool,"planned_id":unique,"plan_missing":plan_missing,
                       "false_done_turn":false_done,"first_executable_turn":None,"first_missed_turn":None,
                       "review_turn":1 if plan_missing else None,"proof":None,"confirmed_omission":True}
    points = timeline(case,row)
    peer_states = defaultdict(list)
    if peer and peer["policy_success"]:
        for p in timeline(case,peer):
            peer_states[p["state"]].append(p)
    for point in points:
        t=point["turn"]
        pending={rid for rid,e in events.items() if e["first_missed_turn"] is None and rid in point["ready"]}
        if not pending:
            continue
        peers=peer_states.get(point["state"],[])
        same_state=set().union(*(p["newly"] for p in peers)) & pending
        # A different ordering alone is legal. Confirm the target on this exact prefix and
        # count only requirements still missing at episode end.
        unproven={rid for rid in pending-same_state if events[rid]["first_executable_turn"] is None}
        actionable=same_state | probe(case,row,t,[gold[rid] for rid in sorted(unproven)])
        for rid in sorted(pending):
            e=events[rid]
            if rid in actionable and e["first_executable_turn"] is None:
                e["first_executable_turn"]=t
            if e["first_executable_turn"] is None:
                continue
            same_tool=any(x["name"]==gold[rid]["name"] for x in row["decisions"][t-1]["parsed_calls"] or [])
            declared=e["planned_id"] and e["planned_id"] in notes[t-1].get("update",{}).get("execute",[])
            if point["stop"] and (rid in actionable or rid in probe(case,row,t,[gold[rid]])):
                reason="stopped_with_executable_target"
            elif e["false_done_turn"]==t:
                reason="marked_done_without_coverage"
            elif declared or (same_tool and counts[gold[rid]["name"]]==1 and not case.get("private_interface")):
                # A peer's valid order, or progress on an unrelated sibling, proves availability only.
                # The model has to commit to this target (or attempt its uniquely requested tool).
                if rid not in actionable and rid not in probe(case,row,t,[gold[rid]]):
                    continue
                reason="declared_batch_left_target_uncovered" if declared else "attempted_unique_tool_without_required_result"
            else:
                continue
            e["first_missed_turn"]=t;e["proof"]=reason
            if e["review_turn"] is None:
                e["review_turn"]=t
    for e in events.values():
        earliest_public_error(e)
        if e["review_turn"] is None:
            e["proof"]="unrecovered_prerequisite_or_no_proven_turn"
        e["kind"]="plan_omission" if e["plan_missing"] else "false_completion" if e["false_done_turn"] else "observed_omission"
        e["missing_prerequisites"]=sorted(missing & set(gold[e["requirement"]].get("dependencies",gold[e["requirement"]].get("depends_on",[]))))
    for e in events.values():
        e["upstream_review_turns"]={r:events[r]["review_turn"] for r in e["missing_prerequisites"] if events[r]["review_turn"]}
    return {"id":case["id"],"required":len(gold)-len(initial_coverage(case,row)),
            "prior_cause":prior_diagnosis,"events":list(events.values()),
            "stopped":row["premature_finish"],"question":case["question"],
            "decisions":[{"turn":t,"tools":row["decisions"][t-1]["parsed_calls"],"update":notes[t-1].get("update",{}),
                          "prompt_sha256":row["decisions"][t-1]["prompt_sha256"]} for t in sorted({
                              t for e in events.values() for t in (e["review_turn"],e["first_missed_turn"],e["false_done_turn"]) if t})]}


def earliest_public_error(event):
    # A groundless done can precede the first occasion on which the lookup is executable.
    done=event["false_done_turn"]
    if done and (event["review_turn"] is None or done<event["review_turn"]):
        event["review_turn"]=done
        if event["proof"] is None:event["proof"]="done_without_required_result"


def attach_public_evidence(engine,packets,panel,models):
    """Replay signed responses to see the initial plan and the actual public results visible at review time."""
    cases={c["id"]:c for c in panel}
    engine.backend.SPLIT="test";engine.backend.data.cache_clear()
    original_prepare=engine.prepare_messages;original_generate=engine.generate
    def preview(content):
        raw=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False,sort_keys=True)
        return {"text":raw[:2200],"characters":len(raw),"sha256":data_digest(raw),"excerpt":len(raw)>2200}
    try:
        for packet in packets:
            case=cases[packet["id"]];row=models[packet["source"]][case["id"]];cursor=0;prefixes={}
            targets={d["turn"] for d in packet["decisions"]}
            def prepare(history,tools):
                turn=cursor+1
                if turn in targets:
                    prefixes[turn]=[preview(msg["content"]) for msg in history if msg["role"]=="tool"]
                return original_prepare(history,tools)
            def generate(ids):
                nonlocal cursor
                response=row["decisions"][cursor];cursor+=1
                return {k:response[k] for k in ("text","completion_tokens","finish_reason","prompt_tokens")}
            engine.prepare_messages=prepare;engine.generate=generate
            replay=engine.evaluate(case)
            if ([d["prompt_sha256"] for d in replay["decisions"]]!=[d["prompt_sha256"] for d in row["decisions"]]
                    or set(replay["missing_gold_ids"])!=set(row["missing_gold_ids"])):
                raise ValueError("Public evidence could not be replayed: "+case["id"])
            packet["initial_plan"]=public_note(row["decisions"][0]).get("plan")
            # Store each distinct model-visible tool message once; its index is specific to the turn's prefix.
            messages={};available={}
            for t in sorted(targets):
                available[str(t)]=[]
                for item in prefixes[t]:
                    messages[item["sha256"]]=item;available[str(t)].append(item["sha256"])
            packet["available_tool_messages_by_turn"]=available;packet["tool_messages"]=messages
    finally:
        engine.prepare_messages=original_prepare;engine.generate=original_generate
    return packets


def collect(engine,bound=None):
    alpha,panel,models,paired=sources() if bound is None else bound
    initial={c["id"]:sorted(initial_coverage(c,models["alpha"][c["id"]])) for c in panel}
    long_ids=[c["id"] for c in panel if len(c["gold_calls"])-len(initial[c["id"]])>=7]
    if len(long_ids)!=168:raise ValueError("The fixed long-workflow panel changed")
    freeze(RUN/"design.json",{"protocol":PROTOCOL,"parent":alpha["adapter_sha256"],"alpha_predictions":paired["baseline_predictions"],
           "feedback_predictions":paired["new_predictions"],"cases":paired["baseline"]["cases_sha256"],"long_ids":long_ids,
           "initial_coverage":initial,"allocation":{"plan_omission":50,"false_completion":50},
           "long_metric":"case has any still-uncovered reference requirement at episode end; denominator all fixed long cases",
           "hp":{"train_examples":100,"learning_rate":1e-5,"epochs":1}})
    dest=RUN/"review/observed-turns.jsonl.gz"
    if dest.exists():
        if digest(dest)!=read(RUN/"review/observed-turns-receipt.json")["sha256"]:raise ValueError("Review ledger changed")
        return stream(dest)
    oldcause={"alpha":{v["id"]:v["answer"]["primary"] for v in stream(LEGACY/"authoring/alpha-oss-reviews.jsonl.gz")}}
    challenger_causes=sorted(LEGACY.glob("feedback-cycles/cycle-*/authoring/transitions/regressed-reviews.jsonl.gz"))
    oldcause["challenger"]={v["id"]:v["answer"]["primary"] for v in stream(challenger_causes[-1])} if challenger_causes else {}
    engine.backend.SPLIT="test";engine.backend.data.cache_clear()
    packets=[]
    for c in panel:
        i=c["id"]
        for name,other in (("alpha","challenger"),("challenger","alpha")):
            v=models[name][i];peer=models[other][i]
            if v["policy_success"] or not v["missing_gold_ids"] or (name=="challenger" and not peer["policy_success"]):
                continue
            pkt=review_episode(c,v,peer,lambda *args:first_actionable(engine,*args),oldcause[name].get(i,"unresolved"))
            pkt["source"]=name;packets.append(pkt)
    archive(dest,packets)
    freeze(RUN/"review/observed-turns-receipt.json",{"sha256":digest(dest),"episodes":len(packets),"requirements":sum(len(p["events"]) for p in packets),
           "trace_schema":"distinct_opportunity_and_committed_or_terminal_miss"})
    return packets
