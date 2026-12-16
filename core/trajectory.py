"""Observable JSON decisions over the current read-only operation catalogue."""

import json
from functools import lru_cache

from core.operations import BUSINESS, LABELS
from core.replay import align_projections, execute_one, parent_ids
from core.schema import GOALS, LIVE_FIELDS, _pairs, validate
from settings import HOME, fingerprint

PROMPT = HOME / "prompts/trajectory.txt"
TITLES = {**GOALS, "answer": "일반 답변", "clarify": "조회 조건 확인"}
MAX_STEPS = 12


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def instruction():
    # Describe every current action, independently of the reference for this question.
    tools = {name: [TITLES[name], fields.split()] for name, fields in LIVE_FIELDS.items()}
    return (
        PROMPT.read_text(encoding="utf8").strip()
        + "\n동작별 설명·허용 인수 "
        + compact(tools)
        + "\n기업 지표 "
        + compact(BUSINESS)
    )


def prompt(case):
    system = instruction()
    context = case.get("context")
    if context:
        rows = context.get("rows") or []
        state = {
            "columns": list(rows[0]) if rows else [],
            "count": len(rows),
            "selection": context.get("selection") or context.get("news_filter"),
        }
        system += "\n선택된 직전 결과 " + compact(state)
    return [{"role": "system", "content": system}, {"role": "user", "content": case["question"]}]


def goal(step):
    """Use request attributes only. Returned values are unavailable at planning time."""
    op = step["op"]
    pieces = list(step.get("names", []))
    pieces += [str(step[k]) for k in ("sector", "group", "term", "cn", "number", "uid") if k in step]
    if "years" in step:
        pieces.append("~".join(map(str, dict.fromkeys(step["years"]))) + "년")
    if "key" in step:
        pieces.append(LABELS.get(step["key"], step["key"]))
    if "metrics" in step:
        pieces += [BUSINESS[k] for k in step["metrics"]]
    if op == "filter":
        sign = {"eq": "=", "gt": ">", "ge": "≥", "lt": "<", "le": "≤", "contains": "포함"}
        pieces += [sign[step["cmp"]], str(step["value"])]
    if op == "rank":
        pieces += [("하위" if step.get("order") == "asc" else "상위") + str(step.get("k", 5)) + "개"]
    if "limit" in step:
        pieces.append("최대 " + str(step["limit"]) + "건")
    if "target" in step:
        pieces.append(
            {
                "table": "표",
                "articles": "기사",
                "papers": "논문",
                "mixed": "기사·논문",
                "synthesis": "종합",
                "company_report": "기업별",
                "recap": "직전 답변",
            }[step["target"]]
        )
    return " ".join([*pieces, TITLES[op]])


def rid(i):
    return f"r{i}"


def plan_for(steps):
    return [
        {"id": rid(i), "goal": goal(s), "tool": s["op"], "after": list(map(rid, parent_ids(s)))}
        for i, s in enumerate(steps, 1)
    ]


def observation(step, rows):
    # Computations use the complete frozen tables. The model sees a bounded, labelled preview.
    if step["op"] == "summary":
        return {
            "source_rows": len(rows),
            "target": step.get("target", "table"),
            "status": "evidence_ready",
        }
    if step["op"] in ("answer", "clarify"):
        return {"route": step["op"]}

    def field(v):
        return v[:240] + "…" if isinstance(v, str) and len(v) > 240 else v

    preview = [{k: field(v) for k, v in r.items()} for r in rows[:12]]
    while len(preview) > 1 and len(compact(preview)) > 1800:
        preview.pop()
    return {
        "row_count": len(rows),
        "rows": preview,
        "preview": len(rows) > len(preview)
        or any(field(v) != v for r in rows[: len(preview)] for v in r.values()),
    }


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
            and item["tool"] in LIVE_FIELDS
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
    steps = []
    for n in sorted(nodes):
        step = dict(nodes[n])
        for key in ("from", "right"):
            if key in step:
                v = step[key]
                step[key] = [index[x] for x in v] if isinstance(v, list) else index[v]
        steps.append(step)
    validate({"steps": steps})
    return steps


class Session:
    """One model action per turn. Observations are fetched only for valid issued calls."""

    def __init__(self, case, lookup=None):
        self.lookup = lookup
        self.case = case
        self.history = prompt(case)
        self.plan = None
        self.steps, self.keys, self.tables, self.receipts = {}, {}, {}, {}
        self.last = {}
        self.closed = False
        self.turn = 0

    def issue(self, raw, finished=True):
        require(not self.closed and finished, "invalid", "post-stop output or unfinished JSON")
        try:
            msg = json.loads(
                raw,
                object_pairs_hook=_pairs,
                parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")),
            )
            return self._apply(msg, raw)
        except Fault:
            raise
        except (
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            ArithmeticError,
            AttributeError,
            RecursionError,
        ) as exc:
            raise Fault("invalid", "malformed JSON or action") from exc

    def _apply(self, msg, raw):
        fields = {"update", "tool_calls"}
        if self.plan is None:
            fields.add("plan")
            check_plan(msg["plan"])
            self.plan = msg["plan"]
        require(isinstance(msg, dict) and set(msg) == fields, "invalid", "unexpected fields")
        u, calls = msg["update"], msg["tool_calls"]
        require(
            isinstance(u, dict)
            and set(u) == {"done", "remaining", "execute", "evidence"}
            and all(type(v) is list for v in u.values())
            and type(calls) is list,
            "invalid",
            "update",
        )
        done = {rid(n) for n in self.steps}
        remaining = {s["id"] for s in self.plan} - done
        if not calls and remaining:
            raise Fault("omission", "early stop")
        for key, expected in (("done", done), ("remaining", remaining)):
            require(len(u[key]) == len(expected) and set(u[key]) == expected, "dependency", key)
        require(len(u["evidence"]) == len(self.last), "dependency", "missing or extra evidence")
        cited = set()
        for ref in u["evidence"]:
            require(
                isinstance(ref, dict) and set(ref) == {"requirement", "call_id", "pointer"},
                "invalid",
                "evidence fields",
            )
            uid = ref["requirement"]
            r = self.last.get(uid)
            require(
                r
                and uid not in cited
                and ref["call_id"] == r["call_id"]
                and valid_pointer(r["output"], ref["pointer"]),
                "dependency",
                "unobserved evidence",
            )
            cited.add(uid)
        ids = u["execute"]
        require(
            len(calls) == len(ids) == len(set(ids)) and set(ids) <= remaining,
            "dependency",
            "repeated or unbound call",
        )
        self.history.append({"role": "assistant", "content": raw})
        if not calls:
            self.closed = True
            return
        self.turn += 1
        batch = {}
        for uid, call in zip(ids, calls, strict=True):
            n = int(uid[1:])
            step = self.plan[n - 1]
            require(set(step["after"]) <= done, "dependency", "parent not observed")
            require(
                isinstance(call, dict)
                and set(call) == {"name", "arguments"}
                and call["name"] == step["tool"]
                and type(call["arguments"]) is dict
                and "op" not in call["arguments"],
                "arguments",
                "call fields",
            )
            node = {"op": call["name"], **call["arguments"]}
            refs = parent_ids(node)
            require(
                all(type(x) is int for x in refs) and list(map(rid, refs)) == step["after"],
                "dependency",
                "call edges",
            )
            batch[n] = node
        try:
            validate_subset({**self.steps, **batch})
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise Fault("arguments", "operation schema") from exc
        outputs = {}
        for j, (n, node) in enumerate(batch.items()):

            def lookup(key, op, parents, n=n, node=node):
                if self.lookup is not None:
                    return self.lookup(n, node, parents)
                require(key in self.case["evidence"], "arguments", "unknown frozen request")
                return self.case["evidence"][key]

            try:
                effective = (
                    node if self.lookup is not None else align_projections([node], self.case["nodes"])[0]
                )
                key, rows = execute_one(effective, self.tables, self.keys, lookup)
            except Fault:
                raise
            except (KeyError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
                raise Fault("arguments", "calculation or source") from exc
            self.steps[n], self.keys[n], self.tables[n] = node, key, rows
            self.receipts[n] = (key, fingerprint(rows))
            outputs[rid(n)] = {
                "call_id": f"t{self.turn}_{j}",
                "tool": node["op"],
                "arguments": calls[j]["arguments"],
                "output": observation(node, rows),
            }
        self.last = outputs
        self.history.append(
            {
                "role": "tool",
                "tool_call_id": f"t{self.turn}",
                "content": compact({"results": list(outputs.values())}),
            }
        )

    def ordered(self):
        return [self.steps[n] for n in sorted(self.steps)]


def teacher(case):
    """Construct targets from checked nodes. Never pass future rows or grading keys to the model."""
    steps = validate({"steps": case["nodes"]})
    plan = plan_for(steps)
    session = Session(case)
    while not session.closed:
        done = [s["id"] for s in plan if int(s["id"][1:]) in session.steps]
        remaining = [s["id"] for s in plan if s["id"] not in done]
        ready = [
            i for i, s in enumerate(plan, 1) if rid(i) in remaining and set(s["after"]) <= set(done)
        ]
        evidence = [
            {"requirement": k, "call_id": v["call_id"], "pointer": citation(v["output"])}
            for k, v in session.last.items()
        ]
        update = {
            "done": done,
            "remaining": remaining,
            "execute": list(map(rid, ready)),
            "evidence": evidence,
        }
        calls = [
            {
                "name": steps[i - 1]["op"],
                "arguments": {k: v for k, v in steps[i - 1].items() if k != "op"},
            }
            for i in ready
        ]
        msg = {"plan": plan} if not done else {}
        session.issue(compact(dict(**msg, update=update, tool_calls=calls)))
    receipts = [session.receipts[i] for i in sorted(session.receipts)]
    if session.ordered() != steps or receipts != list(map(tuple, case["gold"])):
        raise ValueError("Replay mismatch " + case["id"])
    return session.history
