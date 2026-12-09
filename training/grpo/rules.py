"""One adjudicator for both training turns and the 1,500-case paired comparison."""
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

from common import ROOT, digest
from decision_rewards import WEIGHTS, local_scores, token_fields
from process_rewards import HP, graph, require, reward
from rollout_review import public_note

V3 = ROOT / "results/practical-v3-20261209"
SHA = "467ce60bdb19b729a7c6a506e9e04a24256db3d37bc8324fe426fcc0736898e9"
require(digest(V3/"grade_v3.py") == SHA, "Unpinned v3 policy rules")
sys.path.insert(0, str(V3))
import grade_v3 as grader
require(Path(grader.__file__).resolve()==(V3/'grade_v3.py').resolve(),
        "Scoring module changed")
VERSION = "ktl-grpo-v3-mixed200-1"
PENALTY = {"forbidden":.35, "duplicate":.20, "dependency":.30}
AXES = {**WEIGHTS, "plan_graph":.15, **PENALTY}
CONFIG = {**HP, "questions":200, "questions_per_batch":200, "optimizer_steps":1,
          "correct":100, "incorrect":100, "contrast_weight":.25, "tiers":[4,8,16]}


def grade(case, trace, fn):
    return grader.assess(case, trace, fn)


def add_rules(scores, fields, violations, productive):
    """No gain for replacing an illegal call with an empty or unrelated decision.
    A legitimate clean stop after coverage can beat another tool invocation.
    """
    counts = Counter(violations)
    require(set(counts) <= PENALTY.keys(), "Unknown v3 fault")
    scores, fields = dict(scores), dict(fields)
    if counts:
        # Never let a coverage-equivalent but disallowed action collect positive credit.
        scores = {k:v for k,v in scores.items() if v < 0}
        # The binary call/stop loss must not favour an early stop over a prohibited call.
        # Negative signal for disallowed invocations is assigned to the rule axis.
    for k in PENALTY:
        if not counts[k] and (counts or not productive):
            continue
        scores[k] = -min(counts[k], 3) if counts[k] else 1.
        axes = ("arguments","target") if k=="forbidden" else ("target","arguments","stop")
        pos = sorted({i for name in axes for i in fields.get(name,[])})
        if not pos:
            pos = fields.get("stop",[])
        if pos:
            fields[k] = pos
    return scores, fields


def score_turn(engine, item, result, answer, action):
    case, t = item["case"], item["pivot"]
    require(case["dataset"]=="training_diagnostic" and engine.backend.SPLIT=="train", "Training split only")
    fn = engine.grade_policy
    base = reward(case, result, fn.__globals__["coverage"], item["plan"])
    v = grade(case, result, fn)
    # result may contain a harness terminator after the sampled action. Never score it.
    d = result["decisions"][t]
    issues = [i for i in v["issues"] if i["round"]==t]
    faults = [i["type"] for i in issues]
    event = base["events"][t]
    fields = token_fields(engine.TOK, answer["text"], action["action"])
    scores = local_scores(case,result,base,t)
    if t==0 and not d.get("parse_error") and d.get("finish_reason")=="stop":
        plan = public_note(d).get("plan")
        if isinstance(plan,list):
            scores["plan_graph"] = 1. if graph(plan)[1]==graph(item["plan"])[1] else -1.
            # Map plan labels separately from actual calls and from the subsequent update.
            txt = answer["text"]
            l,r = txt.find('"plan"'),txt.find('"update"')
            if 0<=l<r and fields:
                m=engine.TOK(txt,add_special_tokens=False,return_offsets_mapping=True)
                fields["plan_graph"]=[i for i,(a,b) in enumerate(m["offset_mapping"]) if b>l and a<r]
    good = (scores.get("format")==1 and scores.get("stop")==1 and
            scores.get("completion",1)>0 and scores.get("target",1)>0 and
            (bool(event["new"]) or (not d.get("parsed_calls") and v["passed"])))
    scores,fields=add_rules(scores,fields,faults,good)
    return dict(scores=scores,fields=fields,issues=issues,violation_cost=sum(
        PENALTY[k]*min(n,3) for k,n in Counter(faults).items()),
        new=event["new"],faults=sorted(set(faults)|{k for k,v in event["components"].items() if v<0}))


def credit(draws):
    """Within-prefix group-relative, clipped standardization. No advantage for ties."""
    out=[{} for _ in draws]
    for axis,w in AXES.items():
        rows=[(j,d["scores"][axis]) for j,d in enumerate(draws)
              if axis in d["scores"] and d["fields"].get(axis)]
        if not rows or not min(v for _,v in rows)<0<max(v for _,v in rows):
            continue
        mean=fmean(v for _,v in rows)
        scale=max(HP["reward_floor"],pstdev(v for _,v in rows))
        for j,v in rows:
            out[j][axis]=w*max(-3.,min(3.,(v-mean)/scale))
    return out
