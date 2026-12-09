"""Validate complete model decisions before the frozen MCP evaluator executes them."""
import json
import re

VERSION = "complete_policy_decision_v2"
THOUGHT = re.compile(r"<think>.*?</think>", re.DOTALL)
CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
DECISION_KEY = re.compile(r"""["'](?:plan|update|tool_calls|name|function|arguments)["']\s*:""")


def unique_fields(pairs):
    value={}
    for k,v in pairs:
        if k in value:raise ValueError("Duplicate JSON field: "+k)
        value[k]=v
    return value


def parse(raw, tools, legacy):
    if not isinstance(raw, str):
        raise ValueError("Missing assistant output")
    text = THOUGHT.sub("", raw).strip()
    if not text or "<think>" in text or "</think>" in text:
        raise ValueError("Empty final response or incomplete thinking block")
    final = re.fullmatch(r"<(final|answer|final_answer)>\s*(.*?)\s*</\1>",text,re.S)
    if final:
        return parse(final[2],tools,legacy)
    if text.startswith(chr(96) * 3):
        fence = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.S | re.I)
        if not fence or not fence[1].strip():
            raise ValueError("Incomplete fenced decision")
        text = fence[1].strip()
    if "<tool_call" in text or "</tool_call>" in text:
        blocks = CALL_BLOCK.findall(text)
        if not blocks or CALL_BLOCK.sub("", text).strip():
            raise ValueError("Incomplete or mixed tool-call blocks")
        result = []
        for block in blocks:
            part = parse(block, tools, legacy)
            if not part:
                raise ValueError("Empty native tool call")
            result.extend(part)
        return result
    if "<function=" in text:
        return legacy(text, tools)
    looks_json = text.startswith("{") or re.match(r'^\[\s*(?:$|[\]\[{"\d-]|null|true|false)', text)
    if looks_json or DECISION_KEY.search(text):
        # Never search inside a broken outer plan for a nested valid call.
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        if start < 0:
            raise ValueError("Missing JSON decision")
        obj = json.loads(text[start:],object_pairs_hook=unique_fields)
        if isinstance(obj, dict) and "tool_calls" in obj:
            calls = obj["tool_calls"]
        elif isinstance(obj, list):
            calls = obj
        elif isinstance(obj, dict) and any(k in obj for k in ("name","function","tool","tool_name")):
            calls = [obj]
        elif isinstance(obj, dict) and any(isinstance(obj.get(k),str) and obj[k].strip()
                                            for k in ("answer","final","final_answer","response","content")):
            if "plan" in obj or "update" in obj:
                raise ValueError("A plan must give an explicit tool decision")
            return []
        else:
            raise ValueError("Missing explicit decision")
        if not isinstance(calls,list) or any(not isinstance(c,dict) for c in calls):
            raise ValueError("Malformed tool-call array")
        if not calls:
            return []
        return legacy(json.dumps({"tool_calls":calls},ensure_ascii=False),tools)
    if text[0] in "<{" or text in ("]","}"):
        raise ValueError("Incomplete decision markup")
    return legacy(text,tools)


def install(engine):
    legacy = engine.parsed_calls
    engine.parsed_calls = lambda raw, tools=None: parse(raw, tools, legacy)
    engine.PARSER_VERSION = VERSION


def regrade(case, row, legacy, grade):
    """Stop at the first newly invalid decision, using only calls from earlier rounds."""
    for i,d in enumerate(row["decisions"]):
        if d["parsed_calls"] is None:
            return row, None
        try:
            calls = parse(d["raw"],case["tools"],legacy)
            if calls != d["parsed_calls"]:
                raise RuntimeError("Complete decision decoded differently: " + row["id"])
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            turn = d["round"]
            record = {**row,"stopped":False,"flags":["output_parse_failure"],
                      "decisions":[*row["decisions"][:i],{**d,"parsed_calls":None,"parse_error":repr(exc)}],
                      "actual_calls":[c for c in row["actual_calls"] if int(c["id"].split("_")[1]) < turn],
                      "execution_errors":[e for e in row["execution_errors"] if e["round"] < turn],
                      "parser_version":VERSION}
            record.update(grade(case,record))
            record.update(strict_execution_success=False,premature_finish=False)
            kind=("malformed_json" if isinstance(exc,json.JSONDecodeError) else
                  "missing_decision" if str(exc)=="Missing explicit decision" else
                  "empty_or_thinking" if not THOUGHT.sub("",d["raw"] or "").strip() else "invalid_decision")
            return record, {"round":turn,"kind":kind,"reason":str(exc),"prompt_sha256":d["prompt_sha256"]}
    return row, None
