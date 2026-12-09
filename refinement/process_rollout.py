"""Collect original-format MCP interactions from the current policy, using only the frozen train split."""
import gzip
import json
import math
import sqlite3
import tempfile
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

import benchmark1500 as bench
from common import ROOT, CFG, RUN, data_digest, digest, read
from data import question
from process_grpo import active_groups
from process_rewards import HP, VERSION, require, reward
from shared import freeze, steps

RECOVERY = ROOT/"runs/alpha-recovery-turn-100"


def prepare(engine, parent, *, preview=False):
    """Use the recovery experiment's question IDs only. Its edited answers never enter the policy."""
    from error_correction import replay
    from error_mining import eligible, unpack
    from omission_data import conditional_evidence
    from qa_panel import HeldoutIndex, forbidden
    from recovery_pool import choose_actions
    from train_replay import train_case
    require(engine.backend.SPLIT == "train" and not engine.A.response_cache, "Incorrect MCP split or cached rollout")
    require(read(RECOVERY/"experiment.json")["parent"] == parent, "Wrong source alpha")
    pool = eligible()
    held = read(RECOVERY/"holdout.json")
    require(len(set(held["ids"])) == 100 and all(data_digest(pool[k]) == held["row_digests"][k]
            for k in held["ids"]), "Reserved source changed")
    banned, texts = forbidden("original")
    banned.update(held["ids"])
    filtered = HeldoutIndex(texts | {question(pool[k]) for k in held["ids"]})
    selected = RECOVERY/"selection.json"
    allowed = set(read(RECOVERY/"allowed.json")["ids"])
    for f in RECOVERY.glob("refill-*.json"):
        allowed.update(read(f))
    uri = (RECOVERY/"mining.sqlite").as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=15)) as db:
        if selected.exists():
            choice = read(selected)
            require(choice["reviewed_alpha"] == parent["adapter_sha256"] and choice["source_split"] == "train"
                    and choice["heldout"] == digest(RECOVERY/"holdout.json"), "Unbound recovery membership")
            ids = choice["order"]
            mode = "same_questions_as_recovery_sft"
        else:
            # A data-shortage exit in the independent SFT experiment must not require invented OSS labels.
            options = [v for uid, doc in db.execute("SELECT uid,result FROM recovery_scan")
                       if uid in allowed for v in json.loads(doc)["choices"]]
            errors = choose_actions(options)
            used = {v["group"] for v in errors}
            ids = [v["id"] for v in errors]
            good = [i for i, in db.execute("SELECT uid FROM episodes WHERE success=1") if i in allowed and i in pool]
            for uid in sorted(good, key=lambda u:data_digest(["normal",42,u])):
                if len(ids) == HP["questions"]:
                    break
                if uid not in used and not filtered.overlaps(question(pool[uid])):
                    ids.append(uid)
                    used.add(uid)
            mode = "independent_train_80_errors_20_controls"
        require(len(ids) == len(set(ids)) == HP["questions"] and set(ids) <= allowed, "Invalid cohort")
        records, families, questions = {}, set(), set()
        classes = {"failed":[], "control":[]}
        for uid in ids:
            raw, sha, trace_blob, trace_hash = db.execute(
                "SELECT s.raw,s.reference,e.trace,e.sha FROM sources s JOIN episodes e USING(uid) WHERE s.uid=?",
                (uid,)).fetchone()
            row = unpack(raw, sha) if raw else pool[uid]
            trace = unpack(trace_blob, trace_hash)
            group = row.get("parent_uid", uid)
            q = question(row)
            require(trace["parent_sha256"] == parent["adapter_sha256"] and trace["id"] == uid == row["id"]
                    and trace["row_sha256"] == data_digest(row) == sha, "Mismatched alpha provenance")
            require(not ({uid, group, *row.get("source_train_ids", [])} & banned) and q and not filtered.overlaps(q)
                    and group not in families and q not in questions, "Leaked or repeated training question")
            families.add(group)
            questions.add(q)
            case = train_case(row)
            history = steps(row)
            plan = history[0][1]["plan"]
            if case["reference_without_call"]:
                valid = conditional_evidence(row)
                require(valid and {v[0] for v in valid} == set(case["reference_without_call"]), "Unverified waiver")
            # Replay the source once on CPU to check that the scoring reference remains reachable.
            original, _ = replay(engine, case, [row["messages"][i]["content"] for i, _ in history])
            score = reward(case, original, engine.grade_policy.__globals__["coverage"], plan)
            require(score["completed"] and original["strict_execution_success"], "Unreachable reference: "+uid)
            records[uid] = (case, plan, sha)
            classes["control" if trace["policy_success"] else "failed"].append(uid)
    require([len(classes[k]) for k in ("failed","control")] == [80,20], "Expected 80 failed and 20 successful controls")
    # Two controls and eight errors in each generation batch, no eligibility changes based on reward.
    order = []
    for values in classes.values():
        values.sort(key=lambda u:data_digest([VERSION, HP["seed"], u]))
    for i in range(10):
        block = classes["failed"][8*i:8*i+8] + classes["control"][2*i:2*i+2]
        order.extend(sorted(block, key=lambda u:data_digest([VERSION, i, u])))
    selection = {"mode":mode, "ids":order, "source_sha256":{k:records[k][2] for k in order},
                 "n":len(order), "errors":80, "controls":20, "evaluation_overlap":0, "reserved_overlap":0,
                 "reserved_sha256":digest(RECOVERY/"holdout.json"), "teacher_actions_used":0,
                 "long":sum(len(records[k][0]["gold_calls"]) >= 7 for k in order)}
    if not preview:
        freeze(RUN/"selection.json", selection)
    return selection, records


def unpack_sample(reply, ids):
    require(len(reply["choices"]) == 1, "Expected a single sampled decision")
    choice = reply["choices"][0]
    tokens = choice["token_ids"]
    probs = choice["logprobs"]["token_logprobs"]
    require(choice["prompt_token_ids"] == ids and reply["usage"]["prompt_tokens"] == len(ids)
            and len(tokens) == len(probs) == reply["usage"]["completion_tokens"]
            and 0 < len(tokens) <= HP["max_new"] and choice["finish_reason"] in ("stop","length")
            and all(isinstance(i,int) and i >= 0 for i in tokens)
            and all(isinstance(x,(float,int)) and math.isfinite(x) and -9999 < x <= 1e-4 for x in probs),
            "Incomplete response, missing token probabilities, or altered prompt")
    return ({"text":choice["text"], "prompt_tokens":len(ids), "completion_tokens":len(tokens),
             "finish_reason":choice["finish_reason"]}, {"prompt":ids, "action":tokens, "behavior":probs})


def sample(engine, record, sha, seed):
    from error_mining import evaluate
    case, plan, _ = record
    turns = []
    def generate(ids):
        # Only the original public input, this actor's own actions and observed results reach vLLM.
        payload = {"model":"ktl-method-eval", "prompt":ids, "max_tokens":HP["max_new"],
                   "temperature":HP["temperature"], "top_p":1.0, "n":1, "seed":seed+len(turns),
                   "logprobs":1, "return_token_ids":True, "add_special_tokens":False}
        for attempt in range(3):
            try:
                reply = bench.query_api("completions", payload)
                break
            except urllib.error.HTTPError as exc:
                raise RuntimeError("Rollout server error "+str(exc.code)+": "+exc.read(500).decode(errors="replace")) from exc
            except (TimeoutError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2)
        response, saved = unpack_sample(reply, ids)
        turns.append(saved)
        return response
    result = evaluate(engine, case, generate=generate)
    require(len(turns) == len(result["decisions"]) and turns, "No actor decisions")
    score = reward(case, result, engine.grade_policy.__globals__["coverage"], plan)
    return {"id":case["id"], "policy_sha256":sha, "seed":seed, "turns":turns, "score":score,
            "prompt_digests":[d["prompt_sha256"] for d in result["decisions"]],
            "capped":any(d["finish_reason"] == "length" for d in result["decisions"]),
            "observation_sha256":data_digest([result["actual_calls"],result["execution_errors"]])}


def collect(engine, records, parent, index, trial, ids):
    """Commit individual trajectories atomically, then hand one signed group file to the training process."""
    from error_mining import status, unpack
    from sequential_trials import serving_parent
    sha = parent["adapter_sha256"]
    tasks = [(uid, HP["seed"]+((index-1)*len(ids)*HP["group_size"]+i*HP["group_size"]+j)*32)
             for i,uid in enumerate(ids) for j in range(HP["group_size"])]
    binding = dict(index=index, policy=sha, ids=ids, selection=digest(RUN/"selection.json"),
                   experiment=digest(RUN/"experiment.json"), tasks=len(tasks))
    freeze(trial/"sampling.json",binding)
    archive = trial/"rollouts.json.gz"
    dbfile = trial/"pending.sqlite"
    if not archive.exists():
        with closing(sqlite3.connect(dbfile)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS paths(seed INTEGER PRIMARY KEY,sha TEXT,record BLOB)")
            done = {seed:unpack(blob,h) for seed,h,blob in db.execute("SELECT seed,sha,record FROM paths")}
            pending = [(uid,s) for uid,s in tasks if s not in done]
            if pending:
                status("loading_rollout_policy", batch=index, n=len(done), total=len(tasks), policy=sha)
                with serving_parent(parent,index,80,sampled_logprobs=True), ThreadPoolExecutor(
                        max_workers=CFG["evaluation_serving"]["workers"]) as workers:
                    jobs = {workers.submit(sample,engine,records[u],sha,s):(u,s) for u,s in pending}
                    for f in as_completed(jobs):
                        uid, seed = jobs[f]
                        path = f.result()
                        require(path["id"] == uid and path["seed"] == seed, "Sampling worker mismatch")
                        blob = gzip.compress(json.dumps(path, separators=(",",":"),allow_nan=False).encode(),compresslevel=3)
                        with db:
                            db.execute("INSERT INTO paths VALUES (?,?,?)",(seed,data_digest(path),blob))
                        done[seed] = path
                        status("sampling", batch=index, n=len(done), total=len(tasks),
                               rollout_correct=sum(x["score"]["policy"] for x in done.values()))
            paths = [done[s] for u,s in tasks]
            groups = [paths[j:j+HP["group_size"]] for j in range(0,len(paths),HP["group_size"])]
            with tempfile.NamedTemporaryFile(dir=trial,delete=False) as dest:
                dest.write(gzip.compress(json.dumps(groups, separators=(",",":"),allow_nan=False).encode(),compresslevel=3))
            Path(dest.name).replace(archive)
    with gzip.open(archive,"rt") as f:
        groups = json.load(f)
    require([(r["id"],r["seed"]) for g in groups for r in g] == tasks
            and all(r["policy_sha256"] == sha for g in groups for r in g), "Stale rollout archive")
    scores = [r["score"] for group in groups for r in group]
    events = Counter(k for s in scores for e in s["events"] for k in e["components"])
    count = len(active_groups(groups))
    summary = freeze(trial/"rollout-summary.json",dict(paths=len(tasks), groups=len(groups), active=count,
        tied=len(groups)-count, sha256=digest(archive), mean_reward=sum(s["total"] for s in scores)/len(scores),
        context_overflow=sum("context_overflow_no_truncation" in s["flags"] for s in scores),
        output_limit=sum(r["capped"] for group in groups for r in group),
        completed=sum(s["completed"] for s in scores), early=sum(s["early"] for s in scores), events=dict(events)))
    if dbfile.is_file() and not dbfile.is_symlink():
        dbfile.unlink()
    return summary
