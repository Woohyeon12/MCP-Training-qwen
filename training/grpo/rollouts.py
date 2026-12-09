"""Resample the original alpha at each real prefix, with a resumable train-only journal."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, ExitStack
import gzip,sqlite3,json,re

from common import CFG, RUN, data_digest, read, digest
from decision_data import dump, load, packed
from error_mining import evaluate, status, unpack
from grpo_retry import request
from sequential_trials import serving_parent
from shared import freeze
import benchmark1500 as bench
from rules import CONFIG, PENALTY, credit, score_turn, require


def focus_violations(tok,trace,t,answer,action,judgment):
    """Keep an erroneous sibling's cost off the valid calls issued alongside it."""
    issues=judgment["issues"]
    if not issues:
        return judgment
    txt=answer["text"]
    matches=list(re.finditer(r'"tool_calls"\s*:\s*\[',txt))
    calls=trace["decisions"][t].get("parsed_calls") or []
    spans=[]
    if matches:
        p=matches[-1].end()
        decoder=json.JSONDecoder()
        try:
            for call in calls:
                while p<len(txt) and txt[p] in " \r\t\n,":
                    p+=1
                parsed,q=decoder.raw_decode(txt,p)
                if not isinstance(parsed,dict) or parsed.get("name")!=call["name"]:
                    spans=[]
                    break
                spans.append((p,q))
                p=q
        except (ValueError,IndexError):
            spans=[]
    enc=tok(txt,add_special_tokens=False,return_offsets_mapping=True)
    if enc["input_ids"]!=action["action"][:len(enc["input_ids"])]:
        spans=[]
    offsets=enc["offset_mapping"]
    # Error IDs refer to the error ledger, not the success-array index.
    hits={k:set() for k in PENALTY}
    for issue in issues:
        cid=issue["call_id"]
        if cid.startswith("policy_"):
            indices=[int(cid.split("_")[-1])]
        else:
            failed=trace["execution_errors"][int(cid.split("_")[-1])]["call"]
            indices=[j for j,c in enumerate(calls) if c==failed]
        for j in indices:
            if j<len(spans):
                start,end=spans[j]
                hits[issue["type"]].update(i for i,(a,b) in enumerate(offsets) if a<end and b>start)
    for k in {v["type"] for v in issues}:
        if hits[k]:
            judgment["fields"][k]=sorted(hits[k])
        elif len(calls)>1:
            # Unaligned multi-call action: retain audit, omit ambiguous gradient.
            judgment["fields"].pop(k,None)
    # Other negative labels would spread the same violation across all siblings.
    if len(calls)>1:
        for k in ("arguments","target","stop","format"):
            judgment["scores"].pop(k,None)
    judgment["localized"]=all(bool(hits[v["type"]]) for v in issues)
    return judgment


def sample(engine,item,seed):
    t=item["pivot"]
    made=[]
    def reply(ids):
        i=len(made)
        if i<t:
            made.append(None)
            return item["prefix"][i]
        if i==t:
            require(ids==item["prompt"],"Training history changed")
            answer,action=request(ids,seed)
            made.append((answer,action))
            return answer
        require(i==t+1,"Unexpected additional model turn")
        made.append(None)
        return dict(text='{"tool_calls":[]}',finish_reason="stop",completion_tokens=0,prompt_tokens=len(ids))
    trace=evaluate(engine,item["case"],generate=reply)
    require(len(made)>t and made[t],"No action at selected turn")
    answer,action=made[t]
    result=focus_violations(engine.TOK,trace,t,answer,action,score_turn(engine,item,trace,answer,action))
    return dict(id=item["id"],seed=seed,turn=t,sample=action,finish=answer["finish_reason"],
                observation_sha=data_digest([trace["actual_calls"],trace["execution_errors"]]),
                **result)


def needs_more(item,group):
    if not group:
        return True
    if item["role"]=="control":
        return False
    axes={k for delta in credit(group) for k in delta}
    wanted={"wrong_arguments":"arguments","plan_omission":"plan_graph","premature_stop":"stop",
            "false_completion":"completion","execution_error":"arguments"}.get(item["kind"],item["kind"])
    return wanted not in axes


def seed(i,j):
    return CONFIG["seed"]+12000000+32*i+j


def verify_groups(data,groups):
    require(len(groups)==len(data)==200,"Lost train group")
    for i,(item,g) in enumerate(zip(data,groups,strict=True)):
        require(len(g) in CONFIG["tiers"] and (item["role"]=="error" or len(g)==4) and
                all(d["id"]==item["id"] and d["turn"]==item["pivot"] and d["seed"]==seed(i,j)
                    and d["sample"]["prompt"]==item["prompt"]
                    and 0<len(d["sample"]["behavior"])==len(d["sample"]["action"])
                    and all(0<=k<len(d["sample"]["action"]) for ps in d["fields"].values() for k in ps)
                    for j,d in enumerate(g)), "Misbound live rollout")
    return groups


def collect(engine,data,parent):
    archive=RUN/"draws.json.gz"
    pending=RUN/"draws.sqlite"
    engine.A.port=bench.PORT
    bind=freeze(RUN/"rollout-contract.json",dict(selection=digest(RUN/"selection.json"),
                policy=parent["adapter_sha256"],experiment=digest(RUN/"experiment.json"),split="train",
                config=CONFIG,prefixes=[data_digest(x["prompt"]) for x in data]))
    if not archive.exists():
        with ExitStack() as stack:
            db=stack.enter_context(closing(sqlite3.connect(pending)))
            db.executescript("CREATE TABLE IF NOT EXISTS binding(sha TEXT PRIMARY KEY);"
                             "CREATE TABLE IF NOT EXISTS samples(seed INTEGER PRIMARY KEY,sha TEXT,body BLOB);")
            with db:
                db.execute("INSERT OR IGNORE INTO binding VALUES(?)",(data_digest(bind),))
            require(db.execute("SELECT sha FROM binding").fetchall()==[(data_digest(bind),)],"Stale rollout source")
            done={k:unpack(blob,sha) for k,sha,blob in db.execute("SELECT seed,sha,body FROM samples")}
            groups=[[] for _ in data]
            pool=None
            for tier in CONFIG["tiers"]:
                tasks,orders={},{}
                for i,item in enumerate(data):
                    if not needs_more(item,groups[i]):
                        continue
                    orders[i]=[seed(i,j) for j in range(tier)]
                    for s in orders[i]:
                        if s in done:
                            continue
                        if pool is None:
                            status("loading_alpha_for_rollouts",gpu=2,saved=len(done),unique=200)
                            stack.enter_context(serving_parent(parent,1,80,sampled_logprobs=True))
                            pool=stack.enter_context(ThreadPoolExecutor(max_workers=CFG["evaluation_serving"]["workers"]))
                        tasks[pool.submit(sample,engine,item,s)]=s
                n=len(done)+len(tasks)
                for f in as_completed(tasks):
                    s=tasks[f]
                    v=f.result()
                    require(v["seed"]==s,"Seed drift")
                    with db:
                        db.execute("INSERT INTO samples VALUES(?,?,?)",
                                   (s,data_digest(v),gzip.compress(packed(v).encode(),compresslevel=2)))
                    done[s]=v
                    if len(done)%5==0 or len(done)==n:
                        status("sampling",done=len(done),tier_target=n,tier=tier,unique=200)
                for i,keys in orders.items():
                    groups[i]=[done[s] for s in keys]
            require(sum(map(len,groups))==len(done),"Orphaned draws")
            dump(archive,verify_groups(data,groups))
    groups=verify_groups(data,load(archive))
    axes=Counter()
    signals=Counter()
    faults=Counter()
    for x,g in zip(data,groups,strict=True):
        active={k for w in credit(g) for k in w}
        axes.update(active)
        if active:
            signals[x["role"]]+=1
        for d in g:
            faults.update({v["type"] for v in d["issues"]})
    require(sum(signals.values())>0,"All live rollout groups tied")
    summary=freeze(RUN/"draws.json",dict(groups=200,total=sum(map(len,groups)),sha256=digest(archive),
        group_sizes=dict(Counter(str(len(g)) for g in groups)),informative=dict(signals),
        live_violations=dict(faults),group_signal_by_axis=dict(axes),verified_conditional_choices=200))
    if pending.is_file() and not pending.is_symlink():
        pending.unlink()
    return summary
