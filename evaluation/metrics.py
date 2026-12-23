"""Paired metrics and the pre-test model selection policy."""

from statistics import median

from training.reward import SCORING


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
            ("deep", lambda r: r["depth"] >= SCORING["deep_depth"]),
            ("seven_steps", lambda r: len(r["nodes"]) >= SCORING["long_plan_steps"]),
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
