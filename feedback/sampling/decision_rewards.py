"""Evidence-checked local decision rewards and fixed, paired promotion tests.

No hidden reference is inserted in policy prompts. All matching uses the frozen
executor's observations. Evaluation annotations are never used to choose train rows.
"""
import math
import re
from collections import Counter
from statistics import fmean, pstdev

from process_rewards import HP, ids, pointer_ok, require
from rollout_review import public_note

VERSION = "mcp-decision-grpo-v1"
WEIGHTS = dict(target=.20, arguments=.20, completion=.25, stop=.25, format=.10)
LIMIT = dict(premature_stop=30, false_completion=20, paired=20, controls=30)
ARMS = ("B","C","D")


def claims(case, trace):
    """Check each newly completed ID against *earlier* successful, relevant calls.

    A reported task ID belongs to the model's own plan, not the gold ID namespace.
    A continuation may also cite the observations provided in the original prompt.
    """
    actual = {a["id"]:a for a in trace["actual_calls"]}
    # The grader records only the first equivalent call. A second valid source
    # (e.g. the actual detail response as well as full text in search) also counts.
    valid = (set(actual)-set(trace["off_reference_call_ids"])) | {o["id"] for o in case.get("initial_observations",())}
    observed = {o["id"]:(None,o.get("output"),o["id"] in valid) for o in case.get("initial_observations",())}
    declared, prior, out = {}, set(), []
    for i, d in enumerate(trace["decisions"]):
        note = public_note(d)
        if i == 0:
            declared = {n["id"]:n for n in (note.get("plan") or []) if isinstance(n,dict) and isinstance(n.get("id"),str)} if isinstance(note.get("plan"),list) else {}
        u = note.get("update")
        u = u if isinstance(u,dict) else {}
        done = set(u["done"]) if ids(u.get("done")) else set()
        cited = set()
        for ev in u.get("evidence") if isinstance(u.get("evidence"),list) else ():
            if not isinstance(ev,dict):
                continue
            rid,cid,ptr = (ev.get(k) for k in ("requirement","call_id","pointer"))
            if not isinstance(rid,str) or not isinstance(cid,str) or cid not in observed:
                continue
            owner,value,ok = observed[cid]
            after = declared.get(rid,{}).get("after")
            waiver = (isinstance(after,list) and owner in after and ptr=="/rows"
                      and isinstance(value,dict) and value.get("rows")==[])
            if ok and (owner is None or owner==rid or waiver) and pointer_ok(value,ptr):
                cited.add(rid)
        out.append(sorted(done-prior-cited))
        prior |= done
        assigned = u.get("execute") if ids(u.get("execute")) else []
        for j,_ in enumerate(d.get("parsed_calls") or ()):
            key = f"policy_{i}_{j}"
            if key in actual and j < len(assigned):
                observed[f"t{i}_{j}"] = (assigned[j],actual[key].get("output"),key in valid)
    return out


def local_scores(case, result, score, t):
    """Score only the real sampled action, independent of all future policy choices."""
    d = result["decisions"][t]
    event = score["events"][t]
    facts = event["components"]
    if d.get("finish_reason")!="stop" or d.get("parse_error") or d.get("parsed_calls") is None:
        return {"format":-1.0}
    calls = d["parsed_calls"]
    before = set().union(*(set(e["new"]) for e in score["events"][:t]))
    pending = [g for g in case["gold_calls"] if g["id"] not in before]
    require(len(before)+len(event["new"])==event["covered"], "Mismatched evidence ledger")
    ready = Counter(g["name"] for g in pending if set(g.get("dependencies",[]))<=before)
    made = Counter(c["name"] for c in calls)
    clean = not (set(facts) & {"wrong_arguments_or_extra","execution_error","dependency_order","duplicate"})
    gained = len(event["new"])
    note = public_note(d)
    u = note.get("update")
    valid = isinstance(u,dict) and ids(u.get("done")) and ids(u.get("remaining")) and ids(u.get("execute"))
    bad_done = bool(claims(case,result)[t]) or "false_completion" in facts
    valid_stop = (not pending and not calls and valid and not u["remaining"] and not u["execute"]
                  and not bad_done and "format" not in facts)
    out = {"format":1. if clean and "format" not in facts and valid else -1.}
    if valid:
        if bad_done:
            out["completion"] = -1.
        elif "format" not in facts and (facts.get("evidence") or valid_stop):
            out["completion"] = 1.
    if calls:
        out["target"] = 1. if ready and not (made-ready) else -1.
        out["arguments"] = 1. if gained and clean else -1.
        if not pending:
            out["stop"] = -1.
        elif clean and gained:
            out["stop"] = 1.
    else:
        out["stop"] = 1. if valid_stop else -1.
        if pending:
            out["target"] = -1.
    return out


def credit(draws):
    """Within a single public prefix, center each component separately.
    Never reward a uniformly bad group or push gradients onto an unrelated field.
    """
    values = [dict() for _ in draws]
    for axis, weight in WEIGHTS.items():
        relevant = [(j,x["scores"][axis]) for j,x in enumerate(draws) if axis in x["scores"] and x["fields"].get(axis)]
        if not relevant or not min(v for _,v in relevant)<0<max(v for _,v in relevant):
            continue
        avg = fmean(v for _,v in relevant)
        scale = max(HP["reward_floor"],pstdev(v for _,v in relevant))
        for j,v in relevant:
            values[j][axis] = weight*max(-3.,min(3.,(v-avg)/scale))
    return values


def token_fields(tok, text, action):
    """Assign field boundaries only when token IDs are reproduced exactly.
    The policy loss always uses the sampled token IDs and recorded probabilities.
    """
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    tokens, offsets = enc["input_ids"],enc["offset_mapping"]
    if not tokens or tokens!=action[:len(tokens)] or len(action)-len(tokens)>1:
        return {}
    markers = list(re.finditer(r'"(done|remaining|execute|evidence|tool_calls|name|arguments)"\s*:\s*', text))
    fields = {a:set() for a in WEIGHTS}
    for j,m in enumerate(markers):
        start, end = m.end(), markers[j+1].start() if j+1<len(markers) else len(text)
        region = [k for k,(a,b) in enumerate(offsets) if b>start and a<end]
        if not region:
            continue
        key = m[1]
        if key in ("done","remaining","evidence"):
            fields["completion"].update(region)
        if key in ("execute","name"):
            fields["target"].update(region)
        if key in ("tool_calls","execute"):
            fields["stop"].add(region[0])
        if key=="arguments":
            fields["arguments"].update(region)
        fields["format"].add(region[-1])
    if not fields["format"]:
        fields["format"].update(range(max(0,len(tokens)-3),len(tokens)))
    return {k:sorted(v) for k,v in fields.items() if v}


def gate(report, metrics):
    a, b = report["all1500"], report["long168"]
    require(a["n"]==1500 and b["n"]==168 and a["correct"][0]==1398 and a["early"][0]==73
            and a["fixed"]-a["regressed"]==a["correct"][1]-1398 and len(metrics)==2
            and all(x["n"]==1500 for x in metrics), "Inconsistent comparison panel")
    old,new = metrics
    checks = dict(net_gain=a["correct"][1]>1398, fewer_early=a["early"][1]<73,
                  retain_99=(1398-a["regressed"])*100>=1398*99,
                  fewer_false_done=new["false_done"]<old["false_done"],
                  fewer_long_misses=b["missing"][1]<b["missing"][0],
                  no_extra_increase=new["extra"]<=old["extra"],
                  no_post_complete_increase=a["post_complete_cases"][1]<=a["post_complete_cases"][0],
                  no_unreadable_increase=new["unreadable"]<=old["unreadable"])
    return dict(eligible=all(checks.values()),checks=checks,retained=1398-a["regressed"],
                retention=(1398-a["regressed"])/1398)


def diagnostic_metrics(panel,rows):
    require(len(rows)==len(panel)==1500 and set(rows)=={c["id"] for c in panel}, "Missing evaluation rows")
    result = Counter(n=1500,false_done=0,extra=0,unreadable=0)
    for case in panel:
        row = rows[case["id"]]
        bad = claims(case,row)
        # Report a confirmed miss separately from weak provenance. A malformed
        # pointer alone does not prove that a required query was skipped.
        missing_tools = {g["name"] for g in case["gold_calls"] if g["id"] in row["missing_gold_ids"]}
        plan = public_note(row["decisions"][0]).get("plan") if row["decisions"] else None
        tasks = {v["id"]:v.get("tool") for v in plan if isinstance(v,dict) and
                 isinstance(v.get("id"),str) and isinstance(v.get("tool"),str)} if isinstance(plan,list) else {}
        result["false_done"] += int(any(tasks.get(r) in missing_tools for items in bad for r in items))
        result["weak_evidence_cases"] += int(any(bad))
        result["unsupported_claims"] += sum(map(len,bad))
        result["extra"] += int(bool(row["off_reference_call_ids"]))
        result["unreadable"] += int(any(not isinstance(public_note(d).get("update"),dict)
                                        or not ids(public_note(d)["update"].get("done")) or d.get("parse_error")
                                        for d in row["decisions"]) or not row["decisions"])
    return dict(result)


def expected_weight(p, group=4):
    """Exact relative GRPO coefficient for two feasible token alternatives.
    Integrate over k preferred choices in a size-G group; tied groups contribute zero.
    """
    return sum(math.comb(group,k)*p**k*(1-p)**(group-k)*math.sqrt(k*(group-k))/group
               for k in range(1,group))
