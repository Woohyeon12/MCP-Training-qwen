"""Content-based replay signatures. The same plan can run on live or frozen sources."""

from core.operations import calculate
from core.schema import COMPUTE
from settings import fingerprint


def normalized(s):
    v = dict(s)
    op = s["op"]
    if op == "clarify":
        v.pop("reason", None)
    if op in ("stats", "rank"):
        v.setdefault("key", "count")
    if op in ("news", "news_counts"):
        v.setdefault("field", "title")
    if op == "news_counts":
        v.setdefault("by", "month")
    if op in ("similar", "rank"):
        v.setdefault("k", 5)
    if op == "rank":
        v.setdefault("order", "desc")
    if op == "join":
        v.setdefault("how", "inner")
    if op in ("news", "papers", "patents") and "top_cited" not in v:
        v.setdefault("limit", 10)
    if op == "companies" and "names" in v:
        v["names"] = sorted(v["names"])
    return v


def parent_ids(step):
    deps = step.get("from", [])
    return (deps if type(deps) is list else [deps]) + ([step["right"]] if "right" in step else [])


def execute_one(step, tables, keys, sources):
    """Run a ready node against observed parents, keeping the original step numbers."""
    s = normalized(step)
    op = s["op"]
    parents = parent_ids(s)
    payload = dict(s)
    for key in ("from", "right"):
        if key not in s:
            continue
        v = s[key]
        payload[key] = [keys[n] for n in v] if isinstance(v, list) else keys[v]
    signature = fingerprint(payload)
    if op in COMPUTE:
        rows = calculate(s, tables[s["from"]], tables.get(s.get("right")))
    elif op in ("answer", "clarify"):
        rows = [{"route": op}]
    elif op == "summary":
        if not parents or any(not tables[n] for n in parents):
            raise ValueError("No summary evidence")
        rows = [row for n in parents for row in tables[n]]
    else:
        rows = sources(signature, s, [tables[x] for x in parents])
    if len(rows) > 2000:
        raise ValueError("Oversize training table")
    return signature, rows


def execute(plan, sources):
    """Resolve by source signature, execute every numeric operation and bind parent keys.
    Order of independent branches is immaterial. Wrong dependencies cannot borrow gold rows.
    """
    tables = {}
    keys = {}
    records = []
    for idx, step in enumerate(plan, 1):
        signature, rows = execute_one(step, tables, keys, sources)
        keys[idx] = signature
        tables[idx] = rows
        records.append((signature, fingerprint(rows)))
    return records


def align_projections(steps, reference):
    """Reuse frozen evidence keys for a permutation of the same requested columns."""

    def projection(step):
        node = normalized(step)
        metrics = node.get("metrics")
        if node["op"] != "business" or not isinstance(metrics, list):
            return None
        node["metrics"] = sorted(metrics)
        return fingerprint(node)

    order = {projection(s): s["metrics"] for s in reference if s["op"] == "business" and "metrics" in s}
    if not order:
        return steps
    return [{**s, "metrics": order[key]} if (key := projection(s)) in order else s for s in steps]
