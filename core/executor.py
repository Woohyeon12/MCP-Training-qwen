"""Shared graph execution primitives. A frozen reader cannot fall through to a live database."""

from core.operations import calculate

REFERENCE_KEYS = ("from", "right", "requires")
COMPUTE = {"filter", "rank", "stats", "join", "compare", "gap", "share", "total_gap"}


DOCUMENT_READS = {"papers", "news", "news_counts", "patents"}


def remap(step, references):
    """Translate the same edges to compact step IDs or frozen result signatures."""
    result = dict(step)
    for key in REFERENCE_KEYS:
        if key in step:
            value = step[key]
            result[key] = (
                [references[n] for n in value] if isinstance(value, list) else references[value]
            )
    return result


def parents(step):
    """Ordered inputs include data sources, a join partner and observed dependencies."""
    source = step.get("from", [])
    result = list(source) if isinstance(source, list) else [source]
    if "right" in step:
        result.append(step["right"])
    result.extend(step.get("requires", []))
    return result


def _uses_bound_arguments(step, nodes):
    """An explicit term or set of codes already identifies the document request."""
    if step.get("op") not in DOCUMENT_READS or "requires" in step:
        return False
    if not ({"term", "codes"} & step.keys()) or not step["from"]:
        return False
    for ref in step["from"]:
        if type(ref) is not int or not 1 <= ref <= len(nodes):
            return False
        prior = nodes[ref - 1]
        if prior.get("scope") != "registry" and prior.get("op") not in DOCUMENT_READS:
            return False
    return True


def normalize(steps):
    """Distinguish values to bind from evidence already used by the planner."""
    if any(not isinstance(step, dict) for step in steps):
        raise ValueError("단계는 JSON 객체여야 합니다.")

    referenced = {
        ref
        for step in steps
        if step.get("op") != "summary" and isinstance(step.get("from"), list)
        for ref in step["from"]
        if type(ref) is int
    }
    nodes = []
    for index, item in enumerate(steps, start=1):
        step = dict(item)
        if step == {"op": "companies"} and index in referenced:
            step["scope"] = "registry"
        refs = step.get("from")
        if isinstance(refs, list) and step.get("op") != "summary":
            if _uses_bound_arguments(step, nodes):
                step["requires"] = step.pop("from")
            elif len(refs) == 1:
                step["from"] = refs[0]
        nodes.append(step)
    return nodes


def dispatch(step, tables, read):
    """Use the same parent bindings and calculations for the online and recorded readers."""
    op = step["op"]
    if op in ("answer", "clarify"):
        return [{"route": op}]
    inputs = [tables[i] for i in parents(step)]
    if op == "summary":
        if not inputs or any(not rows for rows in inputs):
            raise ValueError("요약할 선행 근거가 부족합니다.")
        return [row for rows in inputs for row in rows]
    if op in COMPUTE:
        return calculate(step, inputs[0], tables.get(step.get("right")))
    if any(not rows for rows in inputs):
        raise ValueError("선행 자료가 부족합니다.")
    if op == "related" and "from" in step:
        import re

        numbers = {str(r.get("number", "")) for r in inputs[0]}
        if len(numbers) != 1 or not re.fullmatch(r"\d{10,20}", next(iter(numbers))):
            raise ValueError("유사 논문의 기준이 될 출원번호 한 건을 먼저 선택하세요.")
        step = {**{k: v for k, v in step.items() if k != "from"}, "number": numbers.pop()}
    rows = read({k: v for k, v in step.items() if k != "requires"}, inputs)
    if op == "news_values" and rows:
        # Only actual annual observations have a year key. Never coerce quarters or months.
        annual = all(
            str(row.get("period", "")).isdigit() and len(str(row["period"])) == 4 for row in rows
        )
        if annual:
            rows = [dict(row, year=int(row["period"])) for row in rows]
        elif step.get("by") == "year":
            raise ValueError("연간 지표가 아닌 관측값을 연도별 표와 결합할 수 없습니다.")
    return rows
