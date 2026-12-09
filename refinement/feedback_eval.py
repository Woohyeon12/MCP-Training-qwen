"""Evaluation-only probes. Training never reads the model's private evaluation histories."""
import hashlib
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark1500 import cases, query_api
from common import data_digest, digest, read
from curriculum import archive
from qa_panel import stream
from shared import freeze
from three_shot_data import AUTH, BASE


def prompt_at(engine, case, row, turn):
    """Replay observed calls up to a real alpha decision, and verify its original public prompt digest."""
    class Captured(Exception):
        pass
    saved_generate=engine.generate; render=engine.prompt_text; pos=0; observed={}
    def rendering(*args,**kwargs):
        text=render(*args,**kwargs)
        observed["sha"]=hashlib.sha256(text.encode()).hexdigest()
        return text
    def generate(ids):
        nonlocal pos
        decision=row["decisions"][pos]; pos+=1
        if observed["sha"]!=decision["prompt_sha256"]:
            raise ValueError("Different history before the feedback diagnostic")
        if pos==turn:
            observed["ids"]=ids
            raise Captured
        return {k:decision[k] for k in ("text","finish_reason","prompt_tokens","completion_tokens")}
    try:
        engine.generate=generate;engine.prompt_text=rendering;engine.evaluate(case)
    except Captured:
        return observed["ids"],observed["sha"]
    finally:
        engine.generate=saved_generate;engine.prompt_text=render
    raise ValueError("Unreachable recorded alpha decision")


def same_batch(calls, expected, finish):
    return (finish=="stop" and isinstance(calls,list) and
            Counter(map(data_digest,calls))==Counter(map(data_digest,expected)))


def run(trial, sha):
    from locked_panel import N, TOOLS, SCORING, fixtures, grade_decisions, simulate
    from policy_decisions import parse
    from score_replay import inputs
    from train_replay import load_engine
    out=trial/"diagnostics";out.mkdir(exist_ok=True)
    source=read(AUTH/"alpha-source.json")
    alpha=BASE/"curriculum/final-holdout"
    receipt=read(alpha/"anchor-receipt.json"); seal=read(alpha/"seal.json")
    held,db=fixtures();anchor_path=alpha/"anchor.jsonl.gz"
    if (receipt["seal"]!=data_digest(seal) or
            receipt["output"]!=digest(anchor_path) or seal["case_sha256"]!=data_digest(held) or
            seal["backend_sha256"]!=data_digest(db) or seal["tools_sha256"]!=data_digest(TOOLS)):
        raise ValueError("Unbound review-independent comparison panel")
    if receipt["sha"]!=source["adapter_sha256"]:
        # A promoted feedback parent already has its own predictions on the identical 32 cases.
        parent=Path(source["trial"])/"diagnostics"
        saved=read(parent/"summary.json");anchor_path=parent/"heldout32.jsonl.gz"
        if (saved["adapter_sha256"]!=source["adapter_sha256"] or saved["heldout32"]["seal"]!=receipt["seal"]
                or saved["heldout32"]["scoring"]!=SCORING or saved["heldout32"]["archive"]!=digest(anchor_path)):
            raise ValueError("Unbound promoted parent on the independent panel")
    fixed=stream(AUTH/"alpha-review-input.jsonl.gz")
    old={x["id"]:x["record"] for x in stream(AUTH/"alpha-errors.jsonl.gz")}
    test={c["id"]:c for c in cases()}
    if len(fixed)!=source["wrong"] or {r["id"] for r in fixed}!=old.keys():
        raise ValueError("Incomplete fixed-prefix evaluation")
    _,_,legacy,_=inputs()
    def query(ids):
        if len(ids)+3072>32768:return {"text":"","finish_reason":"length"}
        return query_api("completions",{"model":"ktl-method-eval","prompt":ids,"temperature":0,
            "top_p":1,"seed":42,"max_tokens":3072})["choices"][0]
    with tempfile.TemporaryDirectory() as tmp:
        engine=load_engine(Path(tmp),save_episode_files=False)
        engine.backend.SPLIT="test";engine.backend.data.cache_clear()
        jobs=[]
        for packet in fixed:
            uid=packet["id"];c=test[uid];turn=packet["event"]["turn"]; r=old[uid]
            ids,h=prompt_at(engine,c,r,turn)
            ref=packet["review_input"]["exact_continuation"]
            if h!=ref["exact_input_sha256"]:raise ValueError("Different reviewed decision")
            jobs.append((c,ids,h,turn,r["decisions"][turn-1],ref["correct_calls"]))
        def probe(job):
            c,ids,h,t,old_d,ref=job; reply=query(ids)
            try:calls=parse(reply["text"],c["tools"],legacy)
            except (ValueError,TypeError,KeyError):calls=None
            return {"id":c["id"],"turn":t,"prompt_sha256":h,"reference":ref,"new_text":reply["text"],
                    "calls":calls,"finish":reply["finish_reason"],"alpha_match":same_batch(old_d["parsed_calls"],ref,old_d["finish_reason"]),
                    "new_match":same_batch(calls,ref,reply["finish_reason"])}
        def run_locked(c):
            def generate(messages):
                text=engine.prompt_text(engine.TOK,messages)
                return query(engine.TOK(text,add_special_tokens=False)["input_ids"])
            return simulate(c,db,generate)
        with ThreadPoolExecutor(max_workers=4) as pool:
            direct=list(pool.map(probe,jobs))
            locked=list(pool.map(run_locked,held))
    def locked_scores(rows):
        by_id={x["id"]:x for x in rows}
        if len(rows)!=N or set(by_id)!={c["id"] for c in held}:raise ValueError("Incomplete independent panel")
        return {c["id"]:grade_decisions(c,by_id[c["id"]]["decisions"],by_id[c["id"]]["flags"]) for c in held}
    a,b=locked_scores(stream(anchor_path)),locked_scores(locked)
    archive(out/"fixed-prefix.jsonl.gz",direct);archive(out/"heldout32.jsonl.gz",locked)
    return freeze(out/"summary.json",{"adapter_sha256":sha,"parent":source["adapter_sha256"],
        "fixed_prefix":{"n":len(direct),"metric":"order_insensitive_exact_reference_batch",
          "alpha":sum(x["alpha_match"] for x in direct),"feedback":sum(x["new_match"] for x in direct),
          "gained":sum(x["new_match"] and not x["alpha_match"] for x in direct),
          "lost":sum(x["alpha_match"] and not x["new_match"] for x in direct),
          "archive":digest(out/"fixed-prefix.jsonl.gz")},
        "heldout32":{"n":N,"scope":"synthetic calibration MCP, four workflows","scoring":SCORING,
          "seal":receipt["seal"],"archive":digest(out/"heldout32.jsonl.gz"),
          "scores":{k:{"alpha":sum(x[k] for x in a.values()),"feedback":sum(x[k] for x in b.values())}
                    for k in ("correct","structural_correct","early")}}})
