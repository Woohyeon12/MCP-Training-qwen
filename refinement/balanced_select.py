"""Stratify real failures. Neither reference continuations nor eval answers are ever mined as actions."""
import copy
import json
import lzma
from collections import Counter,defaultdict

from balanced_mining import run_batch,summarize
from common import ROOT,RUN,data_digest,digest,read,write
from data import question
from error_correction import prepare,Skip
from error_mining import unpack
from qa_panel import forbidden,HeldoutIndex
from shared import steps,freeze

WORD_SHA="ffd98d4b25734f0d28f5cf575f608ebb2dd92199dbe69f8a249523572cb838ee"
TYPES=("omission","filter","entity","document")
LEVELS=(1,2,3,4,5)


def categorize(item):
    """The unit is the first irrecoverable decision and its actual target, not every downstream omission."""
    from protocol import call_key
    t=item["turn"]
    spec=item["spec"]
    attempted=item["material"]["failed"]["tool_calls"]
    counts=Counter(call_key(a) for a in attempted)
    unfilled=[]
    for gold,expected in zip(spec["ready"],spec["calls"]):
        k=call_key(expected)
        if counts[k]:
            counts[k]-=1
        else:
            unfilled.append((gold,expected))
    extra=[]
    for act in attempted:
        if counts[call_key(act)]:
            extra.append(act)
            counts[call_key(act)]-=1
    key=item["kind"]
    target=unfilled[0][0] if unfilled else spec["ready"][0]
    family="omission"
    changed=[]
    # 잘못된 응답 뒤에 하위 도구를 호출하려 한 경우에는 그 호출을 인수 치환으로 분류하지 않는다.
    # 복구 검증기가 앞선 실패 조회를 실제로 다시 실행할 수 있는지 별도로 확인한다.
    if key not in ("premature","false_completion","plan_omission","retry_after_error","remaining_stop"):
        pairs=[]
        for rid,a in unfilled:
            for b in extra:
                if a["name"]!=b["name"]:continue
                # Empty default strings and omitted default-valued fields are the same MCP request.
                left,right=json.loads(call_key(a))[1],json.loads(call_key(b))[1]
                diff=sorted(k for k in set(left)|set(right) if left.get(k)!=right.get(k))
                if diff:pairs.append((len(diff),rid,diff,a["name"]))
        if pairs:
            _,target,changed,name=min(pairs)
            if set(changed)&{"stock_code","business_number","company_name"}:
                family="entity"
            elif set(changed)&{"cn","url_md5","applicate_number","term","query"}:
                family="document"
            else:
                family="filter"
        elif extra and unfilled:
            raise Skip("unmatched substitution is not a clean omission")
        elif not unfilled:
            raise Skip("unable to isolate failing requirement")
    graph={g["id"]:g["dependencies"] for g in item["case"]["gold_calls"]}
    def depth(k):
        return 1+max([depth(v) for v in graph.get(k,()) if v in graph] or [0])
    dep=depth(target) if key!="plan_omission" else 1
    return family,t+1,{"kind":key,"target":target if key!="plan_omission" else "initial_plan",
                       "fields":changed,"dependency":dep,"decision":t+1}


def diagnose(engine,db,pool,parent,uid,tr):
    try:
        item=prepare(engine,parent,pool[uid],tr)
        family,t,info=categorize(item)
        if not 0<t<=len(tr["decisions"]):raise Skip("out of range")
        info["material"]=data_digest(item["material"])
        args=uid,family,t,json.dumps(info,ensure_ascii=False),1,""
    except (Skip,KeyError,IndexError,TypeError) as ex:
        args=uid,"",0,"{}",0,str(ex)[:180]
    with db:
        db.execute("INSERT INTO diagnosis VALUES(?,?,?,?,?,?)",args)


def catchup(engine,db,pool,parent):
    db.execute("PRAGMA busy_timeout=120000")
    todo=db.execute("SELECT e.uid,trace,sha FROM episodes e LEFT JOIN diagnosis d ON e.uid=d.uid "
                    "WHERE success=0 AND d.uid IS NULL ORDER BY seq").fetchall()
    for i,(uid,blob,sha) in enumerate(todo):
        diagnose(engine,db,pool,parent,uid,unpack(blob,sha))
        if not i%10:summarize(db,"checking_failures",checked=i+1,pending=len(todo)-i-1)


def archived(pool):
    """Use one alternative from the original train release for an existing, verifiably identical plan."""
    path=RUN/"train-wording.json.xz"
    if digest(path)!=WORD_SHA:raise ValueError("Unexpected train archive")
    orig=json.loads(lzma.decompress(path.read_bytes()))
    plans=defaultdict(list)
    for a in orig["rows"]:
        if a["split"]!="train" or not a["base_plan_id"].startswith("KTL-TP1-train-"):
            raise ValueError("Only train plans allowed")
        plans[a["base_plan_id"]].append(a)
    ids,held=forbidden("original")
    index=HeldoutIndex(held)
    known={question(r) for r in pool.values()}
    ranked=[]
    src=ROOT.parents[2]/"mcp-trajectory-qlora-20261110/source/train.jsonl"
    for r in map(json.loads,src.open(encoding="utf8")):
        a=r["input"]
        parent=a["id"]
        if parent not in pool or a["split"]!="train" or pool[parent].get("balanced_source"):continue
        row=pool[parent]
        batches=[x["tool_calls"] for _,x in steps(row) if x["tool_calls"]]
        if not batches or max(map(len,batches))<2 and len(batches)<3:continue
        if len(row["messages"])<2 or row["messages"][1]["role"]!="user":continue
        base=a["base_plan_id"]
        for alt in sorted(plans[base],key=lambda v:(-len(v["question"]),v["id"])):
            uid=alt["id"]
            if uid in pool or uid in ids:continue
            if not all(str(v) in alt["question"] for c in batches[0] for k,v in c["arguments"].items()
                       if k in ("stock_code","applicate_number","business_number","cn","url_md5") and v):continue
            variant={**row,"id":uid,"messages":list(row["messages"]),"parent_uid":parent,
                     "base_plan_id":base,"balanced_source":"archived"}
            variant["messages"][1]={"role":"user","content":alt["question"]}
            key=question(variant)
            if key in known or index.overlaps(key):continue
            ranked.append((-(sum(map(len,batches))+min(len(batches),4)),data_digest([42,uid]),uid))
            pool[uid]=variant
            known.add(key)
            break
    return [uid for _,_,uid in sorted(ranked)]


def collect(engine,db,pool,parent):
    catchup(engine,db,pool,parent)
    def check(uid,tr):
        diagnose(engine,db,pool,parent,uid,tr)
    if not db.execute("SELECT 1 FROM sources WHERE origin='archived' LIMIT 1").fetchone():
        more=archived(pool)
        run_batch(engine,db,pool,parent,more[:96],"archived",check)
    from balanced_strata import supplement
    supplement(engine,db,pool,parent,check)
