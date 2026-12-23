"""Turn references for the live plan. The model selects offsets, never cache keys."""

import json
from dataclasses import dataclass

from serving import reference as live_reference
from serving.cache import REPORTS
from settings import EXECUTION
from settings import prompt as load_prompt

ACTIONS = {"digest", "titles", "report", "insight", "explain"}
PROMPT = "\n" + load_prompt("context/prompt")


def _lookup_terms(step):
    """Include every positive and negative term when checking for carry-over."""
    for key in ("term", "sector", "affiliation"):
        if isinstance(step.get(key), str) and step[key]:
            yield step[key]
    for key in ("names", "also", "exclude"):
        values = step.get(key)
        if isinstance(values, str):
            values = [values]
        if isinstance(values, list):
            yield from (v for v in values if isinstance(v, str) and v)


def _read(scope, key):
    saved = REPORTS.get(scope, key) if key else None
    return saved["output"] if saved else None


def _schema(data):
    view = live_reference.schema(data, {})
    if not view:
        return {}
    return {**view, "columns": list(view["columns"])}


@dataclass
class Choice:
    source: str
    back: int
    key: str = ""
    table: dict | None = None
    question: str = ""
    item: int | None = None
    branch: int | None = None
    reset: bool = False

    def describe(self):
        value = dict(source=self.source, turn_offset=self.back, required=self.source != "none")
        if self.branch:
            value["table"] = self.branch
        if self.item:
            value["item_index"] = self.item
        if self.reset:
            value["reset"] = True
        return value


class TurnContext:
    """One request's bounded, server-resolved index. No source rows or handles in the prompt."""

    def __init__(self, history, scope, selected=""):
        self.scope = scope
        self.history = history or []
        self.slots = {}
        self.catalog = []
        self.latest = {}
        self.choice = None
        if selected:
            self._add(0, {"reportKey": selected})
        for back, turn in enumerate(reversed(self.history), 1):
            self._add(back, turn)

    def _add(self, back, turn):
        seq = len(self.history) + 1 - back if back else 0
        when = f"{back}회 전" if back else "선택한 표"
        if seq == 1:
            when += " · 처음"
        if back == 1:
            when += " · 직전"
        item = {"turn": seq, "시점": when, "질문": turn.get("user", "직접 선택한 표")[:420]}
        if turn.get("clarification") == "yes":
            item["확인 질문"] = turn.get("assistant", "")[:180]
        rkey, tkey = turn.get("recapKey"), turn.get("reportKey")
        recap = _read(self.scope, rkey)
        if recap and "summary" not in recap:
            tkey, recap = rkey, None
        if recap:
            tkey = recap.get("reportKey")
        table = _read(self.scope, tkey)
        if table and "summary" in table:
            rkey, recap, table = tkey, table, None
        if recap or table:
            self.slots[back] = (rkey if recap else tkey, tkey, recap or {}, table)
            group = tkey or rkey
            if group in self.latest:
                item["동일 자료 최신 turn"] = self.latest[group]
            else:
                self.latest[group] = seq
            item["저장자료"] = _schema(table)
            if table and table.get("selection"):
                item["검색종류"] = table["selection"].get("name")
                term = table["selection"].get("args", {}).get("term")
                if isinstance(term, str) and term:
                    item["검색어"] = term[:100]
            if recap:
                if recap.get("question") != turn.get("user"):
                    item["원조회"] = recap.get("question", "")[:200]
                if recap.get("last_analysis"):
                    item["분석결과"] = recap["last_analysis"]["kind"]
                item["인용수"] = len((recap.get("citations") or {}).get("rows", []))
                branches = recap.get("tables", [])
                if len(branches) > 1:
                    item["표"] = [
                        {"table": i, "대상": b["label"], "열": b["columns"]}
                        for i, b in enumerate(branches, 1)
                    ]
        elif rkey or tkey:
            item["만료"] = True
        self.catalog.append(item)

    def attach(self, prompt, question):
        prompt[0]["content"] += PROMPT
        # Ground the ordinal examples in the actual window without exposing result tokens.
        if self.history:
            n = len(self.history)
            prompt[0]["content"] += (
                f"\n기록은 turn=1부터 {n}까지다. 먼저 현재 요청의 대상, 검색어와 자료 종류가 일치하는 턴을 찾는다. "
                "시점이 더 최근이어도 대상이 다르거나 제외한 자료이면 선택하지 않는다. 일치하는 턴들 중에서만 최근 것을 우선한다. "
                "목록의 번호는 turn이 아니다. 여러 표 중 하나를 요구하면 반드시 table을 명시한다."
            )
        catalog = sorted(self.catalog, key=lambda x: x["turn"])
        payload = {
            "이전 대화(처음부터 시간순)": catalog,
            "마지막 turn": len(self.history),
            "현재 요청": question,
        }
        prompt[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        )

    def resolve(self, obj, question):
        """Validate the model decision before binding any result, including on a retry."""
        self.choice = None
        if not isinstance(obj, dict) or not isinstance(obj.get("route"), str):
            raise ValueError("최상위 JSON에 route를 지정하세요.")
        kind = obj["route"]
        if kind == "summarize":
            # The planner chooses evidence scope independently from the wording of the output.
            basis = obj.pop("basis", None)
            if basis not in ("title", "content"):
                raise ValueError("요약에 사용할 원문 영역을 basis=title 또는 content로 지정하세요.")
            obj["route"] = kind = "titles" if basis == "title" else "digest"
        if kind in ("compare", "stats", "rank", "gap"):
            # Single-operation table syntax carries the exact same typed operands as the general plan.
            operands = {k: obj.pop(k) for k in ("key", "by", "k", "order") if k in obj}
            if "steps" in obj:
                raise ValueError("직전 표 단일 연산에는 steps를 중복 지정하지 마세요.")
            obj.update(route="table", steps=[{"op": "previous"}, {"op": kind, "from": 1, **operands}])
            kind = "table"
        if kind in ACTIONS or kind in ("table", "fields"):
            src = "result"
        elif kind in ("query", "clarification"):
            src = kind
        elif kind in ("quote", "continue"):
            src = "dialogue"
        elif kind in ("new", "answer", "clarify", "research"):
            src = "none"
        else:
            raise ValueError("지원하는 route와 계획 형식을 사용하세요.")
        ctx = {k: obj.pop(k) for k in ("item_index", "table", "reset") if k in obj}
        if kind == "fields" and "item_index" in ctx and "positions" not in obj:
            obj["positions"] = [ctx.pop("item_index")]
        if "turn" in obj:
            seq = obj.pop("turn")
            if type(seq) is not int or not 0 <= seq <= len(self.history) or "back" in obj:
                raise ValueError("이력에 있는 turn 정수 하나만 사용하세요.")
            back = len(self.history) + 1 - seq if seq else 0
        else:
            back = obj.pop("back", 0 if src == "none" else None)
        if kind in ("new", "query", "clarification", "table"):
            del obj["route"]
            if not obj.get("steps"):
                raise ValueError("이 경로는 steps 배열이 필요합니다.")
        if type(back) is not int or not 0 <= back <= len(self.history):
            raise ValueError("현재 대화 범위의 back을 사용하세요.")
        if (src == "none" and back) or (src not in ("none", "result") and not back):
            raise ValueError("독립 질문은 0, 이전 발화 참조는 1 이상을 지정하세요.")
        choice = Choice(src, back, question=question)
        route = obj.get("route")
        steps = obj.get("steps") or []
        first = (
            steps[0].get("op")
            if isinstance(steps, list) and steps and isinstance(steps[0], dict)
            else None
        )
        previous = first == "previous"
        # A unary calculation with exactly one possible input has an unambiguous edge.
        # Never infer a table, operand, sort direction, or reference across branches.
        if (
            kind == "table"
            and previous
            and len(steps) == 2
            and isinstance(steps[1], dict)
            and steps[1].get("op") in ("compare", "stats", "rank", "gap")
        ):
            steps[1].setdefault("from", 1)
        if "reset" in ctx:
            if type(ctx["reset"]) is not bool or ctx["reset"] and src != "none":
                raise ValueError("대화 초기화와 이전 결과 사용은 함께 할 수 없습니다.")
            choice.reset = ctx["reset"]
        if src == "none" and steps:
            previous_text = "".join(t["user"] for t in self.history).casefold()
            for step in steps:
                if not isinstance(step, dict):
                    raise ValueError("조회 단계는 객체로 지정하세요.")
                for term in _lookup_terms(step):
                    if term.casefold() not in question.casefold() and term.casefold() in previous_text:
                        raise ValueError(
                            "독립 검색에는 이전 검색어를 사용할 수 없습니다. 조건을 이어가면 query에 해당 turn을 지정하세요."
                        )
        if src == "result":
            if back not in self.slots:
                raise ValueError(
                    "이 턴의 조회 근거가 없습니다. 저장자료가 있는 적절한 턴을 고르거나 clarify로 확인하세요."
                )
            key, table_key, recap, table = self.slots[back]
            if "table" in ctx:
                branch, tables = ctx["table"], recap.get("tables", [])
                if type(branch) is not int or not 1 <= branch <= len(tables):
                    raise ValueError("선택 가능한 표 번호를 확인하세요.")
                choice.branch = branch
                table_key = tables[branch - 1]["key"]
                # A single-table summary keeps its printed citation numbers and original match evidence.
                if len(tables) > 1 or table_key != recap.get("reportKey"):
                    key = table_key
                table = _read(self.scope, table_key)
                if not table:
                    raise ValueError("지정한 표가 만료되었습니다.")
            if route in ACTIONS:
                choice.key = key
                if route == "explain":
                    index = ctx.get("item_index")
                    if type(index) is not int or not 1 <= index <= 999:
                        raise ValueError("근거 확인에는 item_index로 자료 순번을 지정하세요.")
                    # A number can describe a turn or a document. An explicit citation must
                    # agree with the model's chosen item. Replan, never rewrite its selection.
                    positions = live_reference.explicit_positions(question)
                    if len(positions) == 1 and index != positions[0]:
                        raise ValueError(
                            f"현재 요청의 자료 번호는 {positions[0]}입니다. item_index와 turn을 구분하고 "
                            "이 자료를 인용한 가장 최근의 적합한 턴을 다시 확인하세요."
                        )
                    choice.item = index
            elif route == "fields" or previous:
                if not table:
                    raise ValueError(
                        "해당 turn의 표 중 하나를 최상위 table 정수로 명시하세요. fields는 열 이름, positions는 행 순번입니다."
                    )
                for step in steps:
                    if isinstance(step, dict) and step.get("op") == "filter":
                        literal = step.get("value")
                        if isinstance(literal, str) and literal not in question:
                            raise ValueError(
                                "값을 직접 만들어 필터링할 수 없습니다. 목록의 순번은 fields와 positions를 지정하세요."
                            )
                choice.key, choice.table = table_key, table
            else:
                raise ValueError(
                    "저장 결과는 근거 작업, fields 또는 previous로 시작하는 계획으로 연결하세요."
                )
        elif route in ACTIONS or route == "fields" or previous:
            raise ValueError("기존 근거를 쓰려면 source=result와 해당 turn이 필요합니다.")
        elif src == "dialogue":
            if route not in ("continue", "quote"):
                raise ValueError("대화 자체는 quote 또는 continue를 선택하세요.")
            if route == "quote":
                obj["back"] = back
        elif route in ("continue", "quote"):
            raise ValueError("대화 기록은 source=dialogue로 지정하세요.")
        elif src in ("query", "clarification"):
            turn = self.history[-back]
            if src == "clarification" and turn.get("clarification") != "yes":
                raise ValueError("확인 질문이 있었던 턴을 선택하세요.")
            if not steps or first in ("answer", "clarify"):
                raise ValueError("조건을 이어 조회하려면 검색 steps를 지정하세요.")
            origin = self.slots.get(back)
            prior = origin and origin[2].get("question") or turn["user"]
            if src == "clarification":
                choice.question = prior + "\n추가 조건 " + question
            else:
                # Carry requested entities only. Do not import the prior document type or output request.
                args = [v for s in steps if isinstance(s, dict) for v in _lookup_terms(s)]
                borrowed = [v for v in args if v.casefold() not in question.casefold()]
                if any(v.casefold() not in prior.casefold() for v in borrowed):
                    raise ValueError("이전 대상은 해당 턴의 표기를 사용하세요.")
                choice.question = " ".join([*borrowed, question])
            if len(choice.question) > EXECUTION["max_question_chars"]:
                raise ValueError("조회 조건을 줄여 주세요.")
        for step in steps:
            if isinstance(step, dict):
                # Null optional arguments convey no value, and must never supply a range.
                for name in (
                    "years",
                    "months",
                    "limit",
                    "field",
                    "from",
                    "term",
                    "by",
                    "requires",
                    "also",
                    "exclude",
                    "codes",
                    "names",
                    "number",
                    "window",
                    "uid",
                    "cn",
                    "affiliation",
                ):
                    if name in step and step[name] in (None, "", []):
                        step.pop(name)
        if ("item_index" in ctx and not choice.item) or ("table" in ctx and not choice.branch):
            raise ValueError("자료 번호는 해당 작업에만 지정하세요.")
        self.choice = choice
        return choice
