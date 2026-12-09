"""One shared frozen-alpha rollout batch. Only live sampled actions carry GRPO ratios."""
import gzip
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, ExitStack

import benchmark1500 as bench
from common import CFG, RUN, data_digest, digest, read
from decision_data import dump, load, packed
from decision_rewards import credit, local_scores, token_fields
from error_mining import evaluate, status, unpack
from grpo_retry import request, TIERS
from process_rewards import HP, reward, require
from sequential_trials import serving_parent
from shared import freeze


def sample(engine,item,seed):
    case,t = item["case"],item["pivot"]
    generated = []
    def reply(ids):
        i = len(generated)
        if i<t:
            generated.append(None)
            return item["prefix"][i]
        if i==t:
            require(ids==item["prompt"],"Frozen prefix changed")
            answer,action = request(ids,seed)
            generated.append((answer,action))
            return answer
        # The legacy evaluator requests another turn to expose the observation.
        # End the harness here. This delimiter is never scored or learned.
        require(i==t+1,"Unexpected suffix")
        generated.append(None)
        return dict(text='{"tool_calls":[]}',finish_reason="stop",completion_tokens=0,prompt_tokens=len(ids))
    result = evaluate(engine,case,generate=reply)
    require(len(generated)>t and generated[t], "No sampled decision")
    answer,action = generated[t]
    trace_score = reward(case,result,engine.grade_policy.__globals__["coverage"],item["plan"])
    fields = token_fields(engine.TOK,answer["text"],action["action"])
    scores = local_scores(case,result,trace_score,t)
    return dict(seed=seed,id=item["id"],turn=t,fields=fields,scores=scores,
                finish=answer["finish_reason"],sample=action,
                obs=data_digest([result["actual_calls"],result["execution_errors"]]),
                new=trace_score["events"][t]["new"],faults=sorted(k for k,v in
                trace_score["events"][t]["components"].items() if v<0))


def useful(draws):
    return any(credit(draws))


def collect(engine,states,parent):
    archive = RUN/"draws.json.gz"
    pending = RUN/"draws.sqlite"
    engine.A.port = bench.PORT
    records = states["errors"]
    info = freeze(RUN/"rollout-contract.json",dict(selection=digest(RUN/"selection.json"),
                  policy=parent["adapter_sha256"],tiers=list(TIERS),temperature=HP["temperature"],
                  prefix=[data_digest(x["prompt"]) for x in records],seed=HP["seed"],split="train"))
    if not archive.exists():
        with ExitStack() as stack:
            db = stack.enter_context(closing(sqlite3.connect(pending)))
            db.executescript("CREATE TABLE IF NOT EXISTS binding(sha TEXT PRIMARY KEY);"
                             "CREATE TABLE IF NOT EXISTS samples(seed INTEGER PRIMARY KEY,sha TEXT,body BLOB);")
            with db:
                db.execute("INSERT OR IGNORE INTO binding VALUES(?)",(data_digest(info),))
            require(db.execute("SELECT sha FROM binding").fetchall()==[(data_digest(info),)],"Stale sampled policy")
            done = {k:unpack(blob,sha) for k,sha,blob in db.execute("SELECT seed,sha,body FROM samples")}
            groups = [[] for _ in records]
            pool = None
            for tier in TIERS:
                jobs, order = {},{}
                for i,item in enumerate(records):
                    if useful(groups[i]):
                        continue
                    order[i] = [HP["seed"]+9000000+i*32+j for j in range(tier)]
                    for seed in order[i]:
                        if seed in done:
                            continue
                        if pool is None:
                            status("loading_alpha_for_rollouts",saved=len(done),gpu=2)
                            stack.enter_context(serving_parent(parent,1,80,sampled_logprobs=True))
                            pool = stack.enter_context(ThreadPoolExecutor(max_workers=CFG["evaluation_serving"]["workers"]))
                        jobs[pool.submit(sample,engine,item,seed)] = seed
                total = len(jobs)+len(done)
                for job in as_completed(jobs):
                    seed = jobs[job]
                    v = job.result()
                    require(v["seed"]==seed,"Sample seed mismatch")
                    with db:
                        db.execute("INSERT INTO samples VALUES(?,?,?)",
                                   (seed,data_digest(v),gzip.compress(packed(v).encode(),compresslevel=2)))
                    done[seed]=v
                    status("sampling_local_decisions",n=len(done),target=total,tier=tier,questions=len(records))
                for i,seeds in order.items():
                    groups[i]=[done[s] for s in seeds]
            require(sum(map(len,groups))==len(done),"Unrecognized cached draws")
            dump(archive,groups)
    groups = load(archive)
    require(len(groups)==50 and len(groups)==len(records),"Missing groups")
    axes, signals = Counter(),Counter()
    for i,(item,draws) in enumerate(zip(records,groups,strict=True)):
        require(len(draws) in TIERS and all(d["id"]==item["id"] and d["turn"]==item["pivot"]
                and d["seed"]==HP["seed"]+9000000+i*32+j and d["sample"]["prompt"]==item["prompt"]
                and len(d["sample"]["action"])==len(d["sample"]["behavior"])>0
                for j,d in enumerate(draws)),"Invalid sample history")
        adv = credit(draws)
        if any(adv):
            signals[item["kind"]]+=1
            axes.update({k for a in adv for k in a})
    summary = freeze(RUN/"draws.json",dict(groups=len(groups),total=sum(map(len,groups)),
                     sha256=digest(archive),by_axis=dict(axes),informative=dict(signals),
                     conditional_branches=len(records),both_tied=len(groups)-sum(signals.values()),
                     aligned_actions=sum(bool(d["fields"]) for g in groups for d in g)))
    require(summary["aligned_actions"]>0,"Action tokenizer mismatch")
    if pending.is_file() and not pending.is_symlink():
        pending.unlink()
    return summary
