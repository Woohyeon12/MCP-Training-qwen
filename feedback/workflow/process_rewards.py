"""Turn-level rewards from executed train MCP observations. No text-similarity or teacher reward."""
import json
import math
from collections import Counter
from statistics import fmean, pstdev

from rollout_review import public_note

VERSION = "mcp-process-grpo-v1"
HP = dict(questions=100, group_size=4, questions_per_batch=10, temperature=0.7, learning_rate=5e-7,
          kl_beta=0.02, clip=0.2, seed=42, grad_clip=1.0, max_turns=14, max_calls=24,
          max_new=3072, context=32768, reward_floor=0.15, max_clip_fraction=0.50)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def graph(plan):
    """Canonical structural signatures ignore requirement labels and order. Reject cycles and dangling edges."""
    if not isinstance(plan, list) or not 0 < len(plan) <= 48:
        return {}, Counter()
    from common import data_digest
    nodes = {}
    for node in plan:
        if not isinstance(node, dict):
            return {}, Counter()
        uid, tool, after = (node.get(k) for k in ("id", "tool", "after"))
        if (not isinstance(uid, str) or not uid or uid in nodes or not isinstance(tool, str) or not tool
                or not isinstance(after, list) or not all(isinstance(x, str) for x in after)
                or len(set(after)) != len(after)):
            return {}, Counter()
        nodes[uid] = node
    keys = {}
    while len(keys) < len(nodes):
        ready = [i for i, x in nodes.items() if i not in keys and set(x["after"]) <= keys.keys()]
        if not ready:
            return {}, Counter()
        for i in ready:
            keys[i] = data_digest([nodes[i]["tool"], sorted(keys[j] for j in nodes[i]["after"])])
    return nodes, Counter(keys.values())


def pointer_ok(obj, path):
    if not isinstance(path, str) or (path and not path.startswith("/")):
        return False
    try:
        for key in path.split("/")[1:]:
            key = key.replace("~1", "/").replace("~0", "~")
            if isinstance(obj, list):
                if not key.isdecimal():
                    return False
                key = int(key)
            obj = obj[key]
        return True
    except (KeyError, TypeError, IndexError, ValueError):
        return False


def ids(value):
    return isinstance(value, list) and all(isinstance(x, str) for x in value) and len(set(value)) == len(value)


def reward(case, result, coverage, reference_plan):
    """Credit evidence once, only after its prerequisite was visible. Batch members cannot observe each other."""
    require(case["dataset"] == "training_diagnostic" and case["id"] == result["id"], "Non-training reward request")
    gold = {g["id"]: g for g in case["gold_calls"]}
    n = len(gold)
    require(n and n == len(case["gold_calls"]) and result["decisions"], "No usable training trace")
    targets, expected = graph(reference_plan)
    require(targets and gold.keys() <= targets.keys(), "Invalid reference graph")
    declared, structure = graph(public_note(result["decisions"][0]).get("plan"))
    shape_match = bool(declared) and structure == expected
    tools_match = bool(declared) and Counter(x["tool"] for x in declared.values()) == Counter(
        x["tool"] for x in targets.values())
    actual = {a["id"]: a for a in result["actual_calls"]}
    errors = Counter(e["round"] for e in result["execution_errors"])
    earned, observed, seen, missed = set(), {}, set(), set()
    supported, old_done, events = set(), set(), []
    waivers = set(case.get("reference_without_call", []))
    require(waivers == targets.keys() - gold.keys(), "Unverified conditional tasks")
    require(all(set(g.get("dependencies", [])) <= gold.keys() for g in gold.values()), "Missing required prerequisite")
    positive = negative = 0.0
    for t, d in enumerate(result["decisions"]):
        require(d["round"] == t and not d["reused_identical_prompt_response"], "Cached or disordered rollout")
        note = public_note(d)
        update = note.get("update")
        if not isinstance(update, dict):
            update = {}
        calls = d.get("parsed_calls") or []
        done, remaining, execute = [update.get(k) for k in ("done", "remaining", "execute")]
        valid_fields = all(map(ids, (done, remaining, execute)))
        if not valid_fields:
            done, remaining, execute = [], [], []
        evidence = update.get("evidence")
        fields_ok = (valid_fields and isinstance(evidence, list) and isinstance(note.get("tool_calls"), list)
                     and bool(declared) and not set(done).intersection(remaining)
                     and set(done + remaining) == declared.keys() and set(execute) <= set(remaining)
                     and len(execute) == len(calls) and old_done <= set(done)
                     and all(declared[u]["tool"] == c["name"] and set(declared[u]["after"]) <= set(done)
                             for u, c in zip(execute, calls))
                     and (t == 0 or "plan" not in note))
        facts = Counter()
        if t == 0 and fields_ok and calls:
            if tools_match:
                facts["requirements"] = .04
            if shape_match:
                facts["graph"] = .04
        if not fields_ok or d.get("strict_plan_error") or d.get("finish_reason") != "stop":
            facts["format"] = -.06
        cited = set()
        for ev in evidence if isinstance(evidence, list) else ():
            if not isinstance(ev, dict):
                continue
            rid, cid = ev.get("requirement"), ev.get("call_id")
            if not isinstance(rid, str) or not isinstance(cid, str) or cid not in observed or rid not in declared:
                continue
            produced, output, valid = observed[cid]
            own = produced == rid
            # Empty-list waivers require a real parent result, not a statement in the model's plan.
            waiver = (shape_match and bool(waivers) and produced in declared[rid]["after"]
                      and ev.get("pointer") == "/rows" and isinstance(output, dict) and output.get("rows") == [])
            if valid and (own or waiver) and pointer_ok(output, ev.get("pointer")):
                cited.add(rid)
        new_done = set(done) - old_done
        if new_done & cited:
            facts["evidence"] = .05 * len(new_done & cited) / len(targets)
        supported.update(cited & set(done))
        earlier_misses = missed.copy()
        unsupported = new_done - supported
        if unsupported or (not calls and not remaining and earned != gold.keys() and not d.get("parse_error")):
            facts["false_completion"] = -.20
            # A later real query may rescue a prematurely checked-off task, only once.
            missed.update(u for u in unsupported if u in declared)
        old_done = set(done)
        ready = {k for k, g in gold.items() if k not in earned and set(g.get("dependencies", [])) <= earned}
        gained = set()
        useful = 0
        if errors[t]:
            facts["execution_error"] = -.15 * errors[t]
        for j, c in enumerate(calls):
            action = actual.get(f"policy_{t}_{j}")
            rid = execute[j] if j < len(execute) else None
            key = json.dumps([c["name"], c["arguments"]], sort_keys=True, ensure_ascii=False)
            duplicate = key in seen
            seen.add(key)
            if action is None:
                if rid in declared:
                    missed.add(rid)
                continue
            matches = {k: why for k, g in gold.items()
                       for ok, why in [coverage(g, action, case["question"])] if ok}
            accepted = (ready & matches.keys()) - gained
            # The historical grader allows a full, untruncated document embedded in a search response.
            for k, why in matches.items():
                if (why == "same_document_complete_captured_text_already_available"
                        and set(gold[k].get("dependencies", [])) <= earned | accepted and k not in earned | gained):
                    accepted.add(k)
            if duplicate or (matches and matches.keys() <= earned | gained):
                facts["duplicate"] -= .10
            elif not matches:
                facts["wrong_arguments_or_extra"] -= .15
            elif not accepted:
                facts["dependency_order"] -= .15
            if not accepted and rid in declared:
                missed.add(rid)
            if accepted:
                if rid in earlier_misses and rid in missed and declared[rid]["tool"] == c["name"]:
                    facts["recovered"] += .05
                    missed.remove(rid)
                gained.update(accepted)
                useful += 1
            observed[f"t{t}_{j}"] = (rid, action["output"], bool(accepted))
        if gained:
            facts["coverage"] = .16 * len(gained) / n
            facts["grounded_arguments"] = .06 * useful / n
            if useful >= 2:
                facts["parallel"] = .04 * useful / n
        earned.update(gained)
        # Fixed budgets: a growing number of lookups or a deliberate error cannot outscore clean completion.
        pos = min(max(0., .40 - positive), sum(v for v in facts.values() if v > 0))
        neg = min(max(0., .40 - negative), -sum(v for v in facts.values() if v < 0))
        positive += pos
        negative += neg
        events.append({"turn": t, "components": dict(facts), "process": pos-neg, "covered": len(earned),
                       "new": sorted(gained), "required": n})
    strict_stop = bool(fields_ok and not calls and not remaining and not d.get("parse_error")
                       and d.get("finish_reason") == "stop" and result["stopped"])
    completed = bool(earned == gold.keys() and result["policy_success"] and strict_stop)
    if completed:
        terminal = 1. if not negative and result["strict_execution_success"] and not result["off_reference_call_ids"] else .55
    else:
        terminal = -1.
    return {"events": events, "terminal": terminal, "total": terminal+positive-negative, "completed": completed,
            "policy": bool(result["policy_success"]), "early": bool(result["premature_finish"]),
            "missing": len(gold.keys()-earned), "flags": result["flags"]}


def advantages(scores, hp=HP):
    """Group-relative terminal outcome plus centered future process credit per active turn.

    Center process returns only among siblings still active at that turn. Keep terminal credit
    relative to all siblings, including those already stopped. No artificial padding reward.
    """
    require(len(scores) == hp["group_size"] and all(s["events"] for s in scores), "Incomplete rollout group")
    terminal = [s["terminal"] for s in scores]
    future = []
    for s in scores:
        tail, acc = [], 0.
        for event in reversed(s["events"]):
            acc += event["process"]
            tail.append(acc)
        require(math.isclose(s["total"], s["terminal"]+acc, abs_tol=1e-7), "Inconsistent reward ledger")
        future.append(tail[::-1])
    scale = max(hp["reward_floor"], pstdev(s["total"] for s in scores))
    means = [fmean(tail[t] for tail in future if t < len(tail)) for t in range(max(map(len, future)))]
    baseline = fmean(terminal)
    return [[max(-3., min(3., (end-baseline + x-means[t])/scale)) for t,x in enumerate(tail)]
            for end,tail in zip(terminal,future)]
