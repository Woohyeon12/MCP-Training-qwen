"""Matched v3 scoring. The model only sees the original locked inference requests."""
import json
from pathlib import Path
from collections import Counter
from common import RUN, read, digest, data_digest
from decision_data import dump,load
from decision_rewards import diagnostic_metrics
from sequential_data import predictions, ORIGINAL
from shared import freeze
import benchmark1500 as bench
from rules import V3, SHA, grade, grader, require, PENALTY

MANIFEST="abf29adc89e90ea16a396c6131117b7406dd87703fb2036a1a5aea8d8a6236a4"


def references():
    folder=V3/"data"
    require(digest(folder/"manifest.json")==MANIFEST,"Unpinned v3 manifest")
    meta=read(folder/"manifest.json")
    require(meta["source_panel"]==bench.CASE_SHA and all(
        digest(folder/k)==v for k,v in meta["files"].items()),"Changed v3 labels")
    old={c["id"]:c for c in bench.cases()}
    cases=dict(old)
    changed={v["id"] for v in read(folder/"changes.json")}
    ids=set()
    for line in (folder/"test_private.jsonl").read_text(encoding="utf8").splitlines():
        c=json.loads(line)
        key=c["id"]
        base=old[key]
        require(key not in ids and base["dataset"]=="curated500" and
                (key in changed)==any(c[k]!=base[k] for k in c) and
                c["initial_observations"]==base["initial_observations"] and
                [g["output"] for g in c["gold_calls"]]==[g["output"] for g in base["gold_calls"]],
                "Unmatched corrected case")
        cases[key]={**base,**c}
        ids.add(key)
    require(len(changed)==39 and len(ids)==500 and len(cases)==1500,"Missing labels")
    return cases,changed


def score(model):
    trial=Path(model["trial"])
    path=trial/"policy1500"
    require(read(path/"binding.json")["adapter_sha256"]==model["adapter_sha256"],"Wrong evaluation model")
    rows=predictions(trial)
    cases,changed=references()
    fn=bench.grade_function()
    long_ids=set(read(ORIGINAL/"design.json")["long_ids"])
    require(len(long_ids)==168 and long_ids<=set(cases) and set(rows)==set(cases),"Unmatched panel")
    diagnostics=diagnostic_metrics(list(cases.values()),rows)
    items={}
    for uid,c in cases.items():
        row=rows[uid]
        v=grade(c,row,fn)
        issues=v["issues"]
        items[uid]=dict(group=bench.group(c),long=uid in long_ids,corrected=uid in changed,
                       v2=int(row["policy_success"]),ok=int(v["passed"]),strict=int(v["strict"]),
                       early=int(v["premature"]),missing=int(bool(v["missing"])),issues=issues,
                       extra=int(bool(row["off_reference_call_ids"])),error=int(bool(row["execution_errors"])),
                       **{k:int(any(x["type"]==k for x in issues)) for k in PENALTY})
    return dict(items=items,diagnostics=diagnostics,adapter=model["adapter_sha256"],
                version=grader.VERSION,scorer=SHA,labels=MANIFEST,panel=bench.CASE_SHA,
                saved_sha256=digest(path/"episodes.jsonl.gz"))


def counts(items):
    values=list(items)
    return dict(n=len(values),**{k:sum(row[k] for row in values) for k in
        ("ok","strict","v2","early","missing","extra","error",*PENALTY)},
        violation_questions=sum(bool(row["issues"]) for row in values),
        violations={k:sum(i["type"]==k for row in values for i in row["issues"]) for k in PENALTY})


def slices(items):
    return {"all1500":list(items),
            "practical500":[k for k,v in items.items() if v["group"]!="generated"],
            "lookup400":[k for k,v in items.items() if v["group"]=="practical_lookup"],
            "behavior_proxy100":[k for k,v in items.items() if v["group"]=="practical_behavior_proxy"],
            "generated1000":[k for k,v in items.items() if v["group"]=="generated"],
            "long168":[k for k,v in items.items() if v["long"]],
            "unchanged1461":[k for k,v in items.items() if not v["corrected"]],
            "corrected39":[k for k,v in items.items() if v["corrected"]]}


def paired(base,new):
    a,b=base["items"],new["items"]
    require(set(a)==set(b) and all(base[k]==new[k] for k in ("version","scorer","labels","panel"))
            and slices(a)==slices(b),"Different grading panels")
    out={}
    for key,ids in slices(a).items():
        before,after=[counts(data[i] for i in ids) for data in (a,b)]
        fixes=[i for i in ids if not a[i]["ok"] and b[i]["ok"]]
        losses=[i for i in ids if a[i]["ok"] and not b[i]["ok"]]
        require(len(fixes)-len(losses)==after["ok"]-before["ok"],"Incorrect paired delta")
        out[key]=dict(alpha=before,candidate=after,fixed=len(fixes),regressed=len(losses),
                      net=len(fixes)-len(losses),retained=before["ok"]-len(losses))
        if key=="all1500":
            out[key].update(fixed_ids=fixes,regressed_ids=losses)
    return out


def gate(table,old_diag,new_diag):
    report=table["all1500"]
    a,b=report["alpha"],report["candidate"]
    require(a["n"]==b["n"]==1500 and a["ok"]==1282 and a["v2"]==1398
            and table["practical500"]["alpha"]["ok"]==337,"Baseline drift")
    checks=dict(net_gain=report["net"]>0,retain_99=report["retained"]*100>=99*a["ok"],
                no_more_early=b["early"]<=a["early"],fewer_violations=b["violation_questions"]<a["violation_questions"],
                no_more_long_misses=table["long168"]["candidate"]["missing"]<=table["long168"]["alpha"]["missing"],
                no_more_extra=b["extra"]<=a["extra"],no_more_false_done=new_diag["false_done"]<=old_diag["false_done"],
                no_more_unreadable=new_diag["unreadable"]<=old_diag["unreadable"],
                practical_not_worse=table["practical500"]["net"]>=0,
                unchanged_not_worse=table["unchanged1461"]["net"]>=0)
    for k in PENALTY:
        checks[k+"_not_worse"]=(b[k]<=a[k] and b["violations"][k]<=a["violations"][k])
    return dict(eligible=all(checks.values()),checks=checks,retention=report["retained"]/a["ok"])


def baseline(alpha):
    path=RUN/"scores/alpha.json.gz"
    path.parent.mkdir(exist_ok=True)
    report=RUN/"baseline.json"
    if report.exists():
        saved=read(report)
        require(digest(path)==saved["score_sha"] and saved["alpha"]==alpha and saved["scorer"]==SHA
                and saved["labels"]==MANIFEST and saved["saved_sha"]==digest(
                    Path(alpha["trial"])/"policy1500/episodes.jsonl.gz"),"Changed baseline")
        return load(path)
    a=score(alpha)
    table=paired(a,a)
    require(not gate(table,a["diagnostics"],a["diagnostics"])["eligible"],"Tie promoted")
    dump(path,a)
    freeze(report,dict(alpha=alpha,score_sha=digest(path),saved_sha=a["saved_sha256"],scorer=SHA,labels=MANIFEST,
        metrics={k:v["alpha"] for k,v in table.items()},diagnostics=a["diagnostics"]))
    return a


def compare(alpha,model,proof):
    a=baseline(alpha)
    b=score(model)
    table=paired(a,b)
    require(proof["n"]==1500 and proof["correct"]==table["all1500"]["candidate"]["v2"],
            "Native grader disagrees with archive")
    path=RUN/"scores/candidate.json.gz"
    dump(path,b)
    return freeze(RUN/"comparison-1500.json",dict(protocol=grader.VERSION,scorer=SHA,labels=MANIFEST,
         inference="identical original prompts; 39 corrected references evaluated separately as a sensitivity slice",
         behavior="tool action proxy only",table=table,diagnostics=[a["diagnostics"],b["diagnostics"]],
         gate=gate(table,a["diagnostics"],b["diagnostics"]),candidate=model,alpha=alpha,
         score_sha=digest(path),archive_sha=b["saved_sha256"],experiment=digest(RUN/"experiment.json")))
