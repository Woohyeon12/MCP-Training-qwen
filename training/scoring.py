"""Scoring and selection shared by saved-response tests and on-policy training."""

from collections import Counter, defaultdict
from statistics import median

from core.replay import normalized, parent_ids
from core.schema import COMPUTE
from core.trajectory import Fault, Session, validate_subset
from settings import fingerprint

SCOPE = {
    "term",
    "names",
    "years",
    "months",
    "year_set",
    "group",
    "sector",
    "size",
    "field",
    "measure",
    "limit",
    "top_cited",
    "k",
    "also",
    "exclude",
    "window",
    "number",
    "cn",
    "uid",
    "issuer",
    "recent_years",
}


def attributes(step):
    node = normalized(step)
    if "metrics" in node:
        node["metrics"] = sorted(node["metrics"])
    return {k: v for k, v in node.items() if k not in ("from", "right")}


def overlap(a, b):
    a, b = Counter(a), Counter(b)
    return sum((a & b).values()) / max(sum(a.values()), sum(b.values()), 1) if a or b else 1.0


def facets(plan):
    scope, params, edges = [], [], []
    parents = {}
    for i, node in enumerate(plan, 1):
        args = attributes(node)
        params.append(fingerprint(args))
        scope.extend(fingerprint([k, v]) for k, v in args.items() if k in SCOPE)
        refs = [parents[p] for p in parent_ids(node)]
        parents[i] = fingerprint([args, refs])
        if refs:
            edges.append(fingerprint([node["op"], refs]))
    return scope, params, edges


def grade(case, replies, finished, weights):
    """Score observable actions, bindings and explicit termination, not the wording of goals."""

    ref = list(map(tuple, case["gold"]))
    expected = Counter(ref)
    session = Session(case)
    kind, detail = "", ""
    rewards = []
    for i, raw in enumerate(replies):
        before = Counter(session.receipts.values())
        try:
            session.issue(raw, finished or i + 1 < len(replies))
        except Fault as err:
            kind, detail = err.kind, str(err)
            rewards.append(-1.0)
            break
        after = Counter(session.receipts.values())
        gain = sum(((after & expected) - (before & expected)).values())
        extra = sum(((after - expected) - (before - expected)).values())
        rewards.append((gain - extra) / len(ref))
    hits = Counter(session.receipts.values())
    missing = []
    for j, key in enumerate(ref, 1):
        if hits[key]:
            hits[key] -= 1
        else:
            missing.append(j)
    extra = sum(hits.values())
    calls_ok = not missing and not extra
    passed = bool(replies and finished and not kind and session.closed and calls_ok)
    if passed:
        kind = "correct"
        rewards[-1] += 1.0
    elif not kind:
        if not replies or not finished:
            kind = "invalid"
        elif not session.closed or (missing and not extra):
            kind = "omission"
        elif case["depth"] >= 5 and len(missing) >= 2:
            kind = "complex"
        else:
            kind = "arguments"
        if rewards:
            rewards[-1] -= 1.0
    coverage = 1 - len(missing) / len(ref)
    outcome = "complete" if passed else detail or kind
    result = {
        "passed": passed,
        "raw_pass": calls_ok,
        "served": passed,
        "outcome": outcome,
        "compiled": outcome,
        "first_missing": missing[0] if missing else None,
        "missing": [case["nodes"][j - 1]["op"] for j in missing],
        "coverage": coverage,
        "turn_rewards": rewards,
        "closed": session.closed,
    }
    if kind == "invalid":
        return dict(result, kind=kind, reward=-1.0, components={})
    candidate = validate_subset(session.steps) if session.steps else []
    matched = [i for i in range(1, len(ref) + 1) if i not in missing]
    if kind == "arguments" and case["depth"] >= 5 and len(missing) >= 2:
        kind = "complex"
    return credit(case, candidate, matched, result, weights, kind)


def credit(case, candidate, matched, result, weights, fault=None):
    """Score six measurable plan and execution criteria."""
    expected = case["nodes"]
    exp_ops = [s["op"] for s in expected]
    pred_ops = [s["op"] for s in candidate]
    a, b, c = facets(expected)
    x, y, z = facets(candidate)
    calcs = [i for i, n in enumerate(expected, 1) if n["op"] in COMPUTE]
    verified = calcs or list(range(1, len(expected) + 1))
    # An independent branch is not a dependency error just because it moved.
    parts = {
        "requirements": overlap(exp_ops, pred_ops),
        "scope": overlap(a, x),
        "arguments": overlap(b, y),
        "dependency": overlap(c, z),
        "calculation": sum(i in matched for i in verified) / len(verified),
        "efficiency": len(matched) / max(len(candidate), len(expected)),
    }
    if result["passed"]:
        return dict(result, kind="correct", reward=1.0, components={k: 1 for k in parts})
    if fault:
        kind = fault
    elif len(candidate) < len(expected) and not (Counter(pred_ops) - Counter(exp_ops)):
        kind = "omission"
    elif Counter(b) == Counter(y) and Counter(c) != Counter(z):
        kind = "dependency"
    elif case["depth"] >= 5 and (len(result["missing"]) >= 2 or "summary" in result["missing"]):
        kind = "complex"
    else:
        kind = "arguments"
    value = sum(parts[k] * weights[k] for k in parts) / sum(weights[k] for k in parts)
    # Any failed execution remains below a passing plan, even with similar text.
    penalty = 0.25 if parts["scope"] < 1 or kind in {"omission", "dependency"} else 0.1
    return dict(
        result, kind=kind, reward=round(min(0.55, 1.6 * value - 0.9 - penalty), 6), components=parts
    )


def probe(case, draw, cfg):
    params = cfg["probe"]
    n = params["first"]
    saved = []

    def sample(count):
        for _ in range(count):
            raw, finished = draw(len(saved))
            mark = grade(case, raw, finished, cfg["reward"])
            saved.append({**mark, "raw": raw, "finished": finished})

    sample(n)
    first = sum(x["passed"] for x in saved)
    if first == 0:
        sample(params["retry_zero"])
    elif first <= 2:
        sample(params["retry_rare"])
    errors = Counter(x["kind"] for x in saved if x["kind"] not in {"correct", "invalid"})
    passed = sum(x["passed"] for x in saved)
    if first == n:
        bucket = "retain"
    elif not passed:
        bucket = "review"
    elif not errors:
        bucket = "invalid"
    else:
        bucket = errors.most_common(1)[0][0]
    return {
        "id": case["id"],
        "first": first,
        "success": passed,
        "attempts": len(saved),
        "bucket": bucket,
        "errors": dict(errors),
        "draws": saved,
    }


def select(pool, results, cfg):
    """No test predictions, duplicates, all-wrong rollouts or padding in the update set."""
    cases = {r["id"]: r for r in pool}
    if len(cases) != len(pool) or any(not uid.startswith("pool-mcp-") for uid in cases):
        raise ValueError("Only the train-only pool may enter mining")
    if len({r["id"] for r in results}) != len(results):
        raise ValueError("Duplicate probes")
    budgets = cfg["cohort"]
    buckets = defaultdict(list)
    for row in results:
        uid = row["id"]
        if uid not in cases:
            raise ValueError("Foreign probe")
        if row["bucket"] in budgets:
            buckets[row["bucket"]].append(row)
    chosen = {}
    limits = {}
    n = cfg["probe"]["first"]

    def priority(row):
        hits = row["first"]
        level = 0 if 3 <= hits <= 5 else 1 if 6 <= hits < n else 2 if hits > 0 else 3
        return (level, fingerprint([cfg["seed"], row["id"]]))

    for group, k in budgets.items():
        ranked = sorted(buckets[group], key=priority)
        chosen[group] = [x["id"] for x in ranked[:k]]
        if len(ranked) < k:
            limits[group] = k - len(ranked)
    # A shortage of a rare error class must not discard a full pool of real, recoverable errors.
    # Preserve total failed and retention quotas. Never fill gaps with all-failed, invalid or held-out rows.
    if limits and "retain" not in limits and len(results) >= min(len(pool), 4 * cfg["probe"]["wave"]):
        overflow = [
            r for k, n in budgets.items() if k != "retain" for r in sorted(buckets[k], key=priority)[n:]
        ]
        need = sum(limits.values())
        if len(overflow) >= need:
            for r in sorted(overflow, key=priority)[:need]:
                chosen[r["bucket"]].append(r["id"])
            return {
                "ready": True,
                "shortage": {},
                "reallocated": limits,
                "counts": Counter(r["bucket"] for r in results),
                "selected": chosen,
                "seen": len(results),
                "budget": len(pool),
            }
    return {
        "ready": not limits,
        "shortage": limits,
        "counts": Counter(r["bucket"] for r in results),
        "selected": chosen,
        "seen": len(results),
        "budget": len(pool),
    }


def compare(cases, base, candidate):
    idx = {x["id"]: x for x in cases}
    for rows in [base, candidate]:
        if len(idx) != len(rows) or set(idx) != {r["id"] for r in rows}:
            raise ValueError("Unpaired comparison")
    one = {x["id"]: x for x in base}
    two = {x["id"]: x for x in candidate}

    def stats(ids, table):
        data = [table[i] for i in ids]
        return {
            "n": len(data),
            "correct": sum(x["passed"] for x in data),
            "served": sum(x["served"] for x in data),
            "raw": sum(x["raw_pass"] for x in data),
            "missing": sum(bool(x["missing"]) for x in data),
            "premature": sum(x["kind"] == "omission" for x in data),
            "invalid": sum(x["kind"] == "invalid" for x in data),
            "median_seconds": median(x["seconds"] for x in data) if data else None,
        }

    def summary(ids):
        return {
            "before": stats(ids, one),
            "after": stats(ids, two),
            "recovered": [i for i in ids if not one[i]["passed"] and two[i]["passed"]],
            "lost": [i for i in ids if one[i]["passed"] and not two[i]["passed"]],
        }

    return {
        name: summary([i for i, r in idx.items() if fn(r)])
        for name, fn in [
            ("all", lambda r: True),
            ("deep", lambda r: r["depth"] >= 5),
            ("seven_steps", lambda r: len(r["nodes"]) >= 7),
            ("followup", lambda r: bool(r.get("context"))),
            ("documents", lambda r: r["nodes"][-1]["op"] == "summary"),
        ]
    }


def gate(comparisons):
    """Validation only. Never choose a model on the reserved 500-question panel."""
    if set(comparisons) != {"validation", "unseen"}:
        raise ValueError("Missing independent validation")
    reasons = []
    for name, report in comparisons.items():
        block = report["all"]
        base, after = block["before"], block["after"]
        if not base["n"] or after["correct"] < base["correct"] + int(name == "validation"):
            reasons.append(name + " accuracy")
        if after["served"] < base["served"]:
            reasons.append(name + " service")
        if after["premature"] > base["premature"]:
            reasons.append(name + " omissions")
        deep = report["deep"]
        if deep["after"]["correct"] < deep["before"]["correct"]:
            reasons.append(name + " deep")
    return {"selected": "sft" if reasons else "grpo", "blocked_by": reasons}
