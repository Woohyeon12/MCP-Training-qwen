"""Validate the next action and its references before looking up any evidence."""

from core.executor import remap
from core.schema import FIELDS, MAX_STEPS, validate


def rid(i):
    return f"r{i}"


def citation(output):
    if "route" in output:
        return "/route"
    if "source_rows" in output:
        return "/source_rows"
    if not output["rows"]:
        return "/row_count"
    if output["row_count"] == 1:
        for k in ("code", "cn", "number", "uid", "year", "period", "gap", "count", "sum", "title"):
            if output["rows"][0].get(k) is not None:
                return "/rows/0/" + k
    return "/rows"


def valid_pointer(output, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/") or len(pointer) > 160:
        return False
    if "rows" not in output or not output["rows"]:
        return pointer == citation(output)
    if pointer == "/rows":
        return True
    keys = pointer.split("/")
    if len(keys) != 4 or keys[1] != "rows" or not keys[2].isascii() or not keys[2].isdigit():
        return False
    i = int(keys[2])
    return str(i) == keys[2] and i < len(output["rows"]) and output["rows"][i].get(keys[3]) is not None


class Fault(ValueError):
    def __init__(self, kind, detail):
        self.kind = kind
        super().__init__(detail)


def require(ok, kind, detail):
    if not ok:
        raise Fault(kind, detail)


def check_plan(items):
    require(type(items) is list and 1 <= len(items) <= MAX_STEPS, "invalid", "plan")
    tools = set()
    for i, item in enumerate(items, 1):
        require(
            type(item) is dict
            and set(item) == {"id", "tool", "goal", "after"}
            and item["id"] == rid(i)
            and item["tool"] in FIELDS
            and isinstance(item["goal"], str)
            and item["goal"].strip(),
            "invalid",
            "task",
        )
        require(item["tool"] not in {"answer", "clarify"} or len(items) == 1, "invalid", "mixed routes")
        after = item["after"]
        require(
            type(after) is list and len(after) == len(set(after)) and set(after) <= tools,
            "dependency",
            "forward or repeated dependency",
        )
        tools.add(item["id"])


def validate_subset(nodes):
    """Reindex only the validation view. Parallel branches keep their original plan indices."""
    index = {n: i for i, n in enumerate(sorted(nodes), 1)}
    return validate({"steps": [remap(nodes[n], index) for n in index]})
