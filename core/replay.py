"""Content-based replay signatures. The same plan can run on live or frozen sources."""

from core.executor import dispatch, remap
from core.schema import validate
from settings import EXECUTION, fingerprint
from tools.config import TOOLS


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
        v.setdefault("k", EXECUTION["default_k"])
    if op == "rank":
        v.setdefault("order", "desc")
    if op == "join":
        v.setdefault("how", "inner")
    if op in ("news", "papers", "patents") and "top_cited" not in v:
        v.setdefault("limit", TOOLS["default_limit"])
    if op == "companies" and "names" in v:
        v["names"] = sorted(v["names"])
    return v


def execute_one(step, tables, keys, sources):
    """Run a ready node against observed parents, keeping the original step numbers."""
    signature = fingerprint(remap(normalized(step), keys))
    rows = dispatch(step, tables, lambda bound, inputs: sources(signature, bound, inputs))
    if len(rows) > EXECUTION["max_rows"]:
        raise ValueError("Oversize replay table")
    return signature, rows


def execute(plan, sources):
    """Resolve by source signature, execute every numeric operation and bind parent keys.
    Order of independent branches is immaterial. Wrong dependencies cannot borrow gold rows.
    """
    tables = {}
    keys = {}
    records = []
    for idx, step in enumerate(validate({"steps": plan}), 1):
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
