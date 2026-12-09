"""CPU-only replay of signed policy transcripts. The original predictions and metrics are read-only."""
import argparse
import gzip
import importlib.util
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import benchmark1500 as bench
from common import ROOT, RUN, digest, read, write
from policy_decisions import VERSION, regrade


@lru_cache(maxsize=1)
def inputs():
    source = bench.ORIGINAL/"policy_parse.py"
    manifest = read(RUN/"provenance/policy1500/manifest.json")
    pinned = RUN/"provenance/policy1500/files"/source.relative_to(bench.WORK)
    if digest(source) != manifest["files"][str(source.relative_to(bench.WORK))] or digest(pinned) != digest(source):
        raise ValueError("The original decision parser has changed")
    spec = importlib.util.spec_from_file_location("ktl_pinned_parser",source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prompts=RUN/"provenance/policy1500/initial-prompt-sha.json"
    core=bench.WORK/"mcp-35b-9000-eval-20261106/evaluation_core.py"
    if (digest(prompts)!=manifest["original_prompt_fingerprints_sha256"] or
            digest(core)!=manifest["files"][str(core.relative_to(bench.WORK))]):
        raise ValueError("The frozen prompt index or evidence grader has changed")
    return bench.cases(),read(prompts),module.parsed_calls,bench.grade_function()


def rescore_trial(folder):
    panel,prompts,legacy,grade = inputs()
    archive = folder/"episodes.jsonl.gz"
    binding,proof = read(folder/"binding.json"),read(folder/"summary.json")
    if (binding["cases_sha256"] != bench.CASE_SHA or binding["evaluator_sha256"] != bench.EVAL_SHA
            or binding["adapter_sha256"] != proof["adapter_sha256"] or digest(archive) != proof["predictions_sha256"]):
        raise ValueError("Unbound model or prediction archive")
    old, new = ({k:Counter() for k in bench.GROUPS} for _ in range(2))
    changes = []
    with gzip.open(archive,"rt",encoding="utf8") as stream:
        for case,row in zip(panel,map(json.loads,stream),strict=True):
            k = bench.group(case)
            args = binding["model"],prompts[case["id"]],grade
            old[k].update(bench.count_result(case,row,*args))
            corrected,change = regrade(case,row,legacy,grade)
            new[k].update(bench.count_result(case,corrected,*args))
            if change:
                changes.append({**change,"id":case["id"],"group":k,"before":row["policy_success"],
                                "after":corrected["policy_success"],"strict_before":row["strict_execution_success"],
                                "strict_after":corrected["strict_execution_success"]})
    if {g:dict(v) for g,v in old.items()} != proof["summary"]["by_group"] or {g:v["n"] for g,v in new.items()} != bench.GROUPS:
        raise ValueError("Frozen score or denominator did not reproduce")
    total = sum(new.values(),Counter())
    totals = {k:total[k] for k in next(iter(new.values()))}
    original = proof["summary"]
    if any(original[k]!=sum(v[k] for v in old.values()) for k in totals):
        raise ValueError("Frozen total did not reproduce")
    summary = {**totals,"by_group":{k:dict(v) for k,v in new.items()},
               "cases_sha256":bench.CASE_SHA,"metric_protocol":bench.PROTOCOL}
    return {"adapter_sha256":binding["adapter_sha256"],"predictions_sha256":proof["predictions_sha256"],
            "corrected":summary,"original":original,"changed_episodes":changes}


def holdout():
    sys.path.insert(0,str(ROOT/"refinement"))
    import locked_panel as locked
    anchor=read(locked.FOLDER/"anchor-model.json")["adapter_sha256"]
    published=locked.FOLDER/"comparison-v2.json"
    if not published.exists():published=locked.FOLDER/"comparison.json"
    comparison=read(published)
    if comparison["anchor"]!=anchor:raise ValueError("Final comparison uses a different anchor")
    champion=comparison["champion"]
    identities={"anchor":anchor} if champion==anchor else {"anchor":anchor,"champion":champion}
    models={}
    for role,sha in identities.items():
        items=locked.replay_role(role,sha)
        groups={}
        for family in locked.LABELS:
            rows=[r for r in items.values() if r["family"]==family]
            groups[family]={k:sum(r[k] for r in rows) for k in
                            ("recorded_correct","correct","structural_correct","early","serialized_independent")}
            groups[family]["n"]=len(rows)
        models[role]={"adapter_sha256":sha,"predictions_sha256":digest(locked.artifact(role)[0]),
                      "families":groups,"items":items}
    return {"protocol":locked.SCORING,"n":locked.N,"anchor_is_champion":anchor==champion,
            "used_for_promotion":False,"models":models}


def audit():
    official = read(RUN/"curriculum/results.json")["trials"]
    active = {(int(t["round"]),int(t["slot"])):t for t in official}
    if len(active)!=len(official):raise ValueError("Duplicate official trial")
    rows = []
    for f in sorted(RUN.glob("round-*/trials/*/policy1500/episodes.jsonl.gz")):
        round_no,slot = int(f.parents[3].name.split("-")[1]),int(f.parents[1].name)
        record = rescore_trial(f.parent)
        official_record=active.get((round_no,slot))
        if official_record and any(official_record[k]!=record["original"][k] for k in
                                   ("correct","n","premature","strict_correct","by_group")):
            raise ValueError("Published trial does not match the sealed score")
        rows.append({"round":round_no,"slot":slot,"official":(round_no,slot) in active,**record})
    if {(r["round"],r["slot"]) for r in rows if r["official"]} != set(active):
        raise ValueError("Missing official trial archive")
    official_rows=[r for r in rows if r["official"]]
    kinds={}
    for r in official_rows:
        for item in r["changed_episodes"]:
            count=kinds.setdefault(item["kind"],{"episodes":0,"correct_to_incorrect":0})
            count["episodes"]+=1
            count["correct_to_incorrect"]+=int(item["before"] and not item["after"])
    return {"protocol":bench.PROTOCOL,"parser":VERSION,"parser_sha256":digest(ROOT/"src/policy_decisions.py"),
            "cases_sha256":bench.CASE_SHA,"official_trials":len(official_rows),"official_episodes":1500*len(official_rows),
            "official_change_breakdown":kinds,"trials":rows,"final_holdout":holdout()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    write(args.out,audit())
