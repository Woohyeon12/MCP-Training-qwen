"""Seal the external test-only panel before training. Run its official tool executor in isolation."""
import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from common import CFG, RUN, data_digest, digest, read, write
from shared import freeze

RELEASE = Path("/root/swh_works/ktl/datasets/mcp/unseen_domains")
RELEASE_SHA = "fffac21c860c7aca9a0e0addf2ff95f2893f64f8ce7d286058967c56767d6674"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def membership(directory=RELEASE):
    manifest=read(directory/"RELEASE_MANIFEST.json")
    if digest(directory/"RELEASE_MANIFEST.json")!=RELEASE_SHA or manifest["split"]!="test_only":
        raise ValueError("Unexpected external release")
    for name,sha in {**manifest["runtime_sha256"],"public/cases.jsonl":manifest["public_sha256"],
                     "private/cases.jsonl":manifest["private_sha256"]}.items():
        if digest(directory/name)!=sha:
            raise ValueError("External release changed: "+name)
    groups=defaultdict(list)
    for item in rows(directory/"private/cases.jsonl"):
        groups[item["domain"],item["topology"]].append(item)
    domains=sorted({d for d,_ in groups})
    topologies=sorted({t for _,t in groups})
    if len(domains)!=10 or len(topologies)!=4:
        raise ValueError("Expected ten domains and four workflow structures")
    chosen=[]
    for i,domain in enumerate(domains):
        for j,topology in enumerate(topologies):
            group=sorted(groups[domain,topology],key=lambda x:data_digest(["sequential-holdout-v1",x["id"]]))
            chosen.extend(group[:7+int((i+j)%4 in (0,2))])
    ids=[r["id"] for r in chosen]
    if len(set(ids))!=300 or any(n!=30 for n in Counter(r["domain"] for r in chosen).values()):
        raise ValueError("Incomplete final denominator")
    long=[r["id"] for r in chosen if r["reference_call_count"]>=7]
    if len(long)<100:
        raise ValueError("Too few long workflows")
    return {"release_sha256":RELEASE_SHA,"ids":ids,"long_ids":long,
            "domains":dict(Counter(r["domain"] for r in chosen)),"topologies":dict(Counter(r["topology"] for r in chosen)),
            "max_new_tokens":3072,"context":32768,"training_and_selection_access":"none","metric":"tool_policy"}


def pin():
    from benchmark1500 import cases
    from data import question
    from shared import SOURCE, records
    spec=membership()
    ids=set(spec["ids"])
    public={r["id"]:r for r in rows(RELEASE/"public/cases.jsonl") if r["id"] in ids}
    normalized={question({"messages":[{"role":"user","content":r["question"]}]}) for r in public.values()}
    if len(public)!=300 or len(normalized)!=300:
        raise ValueError("Duplicate sealed items")
    bank=[(r["id"],question(r)) for r in records(SOURCE)]
    bank.extend((r["id"],question({"messages":[{"role":"user","content":r["question"]}]})) for r in cases())
    if any(i in ids or q in normalized for i,q in bank):
        raise ValueError("Final panel overlaps the training or development set")
    return freeze(RUN/"sealed/panel.json",spec)


def evaluate(sha):
    from transformers import AutoTokenizer
    spec=read(RUN/"sealed/panel.json")
    if spec!=membership():
        raise ValueError("Final panel binding changed")
    sys.path.insert(0,str(RELEASE))
    module=importlib.util.spec_from_file_location("external_ktl_policy",RELEASE/"run_eval.py")
    runner=importlib.util.module_from_spec(module)
    module.loader.exec_module(runner)
    from policy_decisions import parse
    legacy_parse=runner.parsed_calls
    runner.parsed_calls=lambda raw,tools=None:parse(raw,tools,legacy_parse)
    grader=freeze(RUN/"sealed/grader.json",{"release":RELEASE_SHA,
                  "terminal_parser":digest(Path(__file__).resolve().parents[1]/"src/policy_decisions.py")})
    out=RUN/"sealed"/sha
    out.mkdir(exist_ok=True)
    args=SimpleNamespace(endpoint="http://127.0.0.1:18974/v1",model="ktl-method-eval",max_new=3072,context=32768,
                         max_rounds=40,max_calls=64,policy_only=True,timeout=480,out=str(out))
    tokenizer=AutoTokenizer.from_pretrained(CFG["base_model"],local_files_only=True)
    public={r["id"]:r for r in rows(RELEASE/"public/cases.jsonl")}
    private={r["id"]:r for r in rows(RELEASE/"private/cases.jsonl")}
    contract=data_digest([spec,sha,vars(args),grader])
    def one(uid):
        path=out/(uid+".json")
        if path.exists():
            result=read(path)
        else:
            result=runner.evaluate(public[uid],private[uid],args,tokenizer,contract)
        if result["id"]!=uid or result["contract_sha256"]!=contract:
            raise ValueError("Unbound external prediction")
        if any(k.startswith(("<urlopen error","HTTP Error","timed out","Remote end closed")) for k in result["flags"]):
            path.unlink(missing_ok=True)
            raise RuntimeError("External model service failed")
        return result
    with ThreadPoolExecutor(max_workers=12) as pool:
        result=list(pool.map(one,spec["ids"]))
    long=set(spec["long_ids"])
    return freeze(out/"scores.json",{"adapter":sha,"n":len(result),"correct":sum(r["score"]["task_success"] for r in result),
        "long_n":len(long),"long_omitted":sum(r["id"] in long and r["score"]["covered_goals"]<r["score"]["total_goals"] for r in result),
        "early":sum(r["score"]["early_stop"] for r in result),"contract":contract})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate",required=True)
    evaluate(parser.parse_args().evaluate)
