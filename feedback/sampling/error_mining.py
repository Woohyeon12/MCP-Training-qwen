"""Mine failed TRAIN episodes with the pinned alpha and the train-only frozen MCP server."""
import gzip
import json
import sqlite3
import tempfile
import types
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

import benchmark1500 as bench
from common import CFG, RUN, data_digest, digest, read, utc, write
from data import question
from omission_review import BASE, LEGACY
from qa_panel import HeldoutIndex, forbidden
from sequential_trials import serving_parent
from shared import SOURCE, freeze, records, steps
from train_replay import load_engine, train_case


def status(stage, **details):
    write(RUN/"control.json", {"updated":utc(), "stage":stage, **details})


def eligible():
    # 이 단계에서만 평가 질문을 중복 배제에 사용한다. 정답이나 모델의 시험 오답은 전달하지 않는다.
    src = SOURCE/"delivery/train.messages.jsonl"
    order = BASE/"data/train-order.json"
    identity = read(LEGACY/"identity.json")
    if digest(src) != identity["source_sha256"] or digest(order) != identity["original_order"]:
        raise ValueError("Alpha source fingerprint mismatch")
    original = set(read(order)[:1000])
    held_ids, held_questions = forbidden("original")
    held = HeldoutIndex(held_questions)
    rows = list(records(SOURCE))
    counts = Counter(map(question, rows))
    if len(rows) != 5000 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training pool changed")
    skips, ranked = Counter(), []
    for row in rows:
        uid, q = row["id"], question(row)
        if not q or counts[q] != 1:
            skips["duplicate_or_empty"] += 1
        elif uid in held_ids or held.overlaps(q):
            skips["held_out"] += 1
        elif row["masked_assistant_indices"] or sum(m["role"]=="user" for m in row["messages"]) != 1:
            skips["ambiguous_recovery"] += 1
        else:
            # 우선순위는 학습 원천의 호출 수·의존성 및 고정 해시뿐이다. 매 실행 모델의 응답으로만 실패를 확정한다.
            calls = [c for _, note in steps(row) for c in note["tool_calls"]]
            n = len(calls)
            depth = len(steps(row))-1
            difficult = n >= 7 or any(c["name"] == "get_paper" for c in calls)
            rank = (not difficult, uid in original, -(n + depth), data_digest(["error-turn",42,uid]))
            ranked.append((rank, uid, row))
    pool = {u:row for _, u, row in sorted(ranked)}
    freeze(RUN/"split.json", {"source":digest(src), "evaluation":bench.CASE_SHA, "available":len(pool),
           "eligible_sha256":data_digest(list(pool)), "excluded":dict(skips), "original_alpha":len(original & set(pool)),
           "jaccard_5gram_exclude_at":0.8, "split":"train", "training_candidates":len(rows)})
    return pool


def evaluate(engine, case, generate=None, observe=None):
    # 각 문항별로 실행기의 전역 이름 공간만 복사해 다른 동시 요청의 프롬프트·응답 혼입을 막는다.
    if engine.backend.SPLIT != "train" or case["dataset"] != "training_diagnostic":
        raise ValueError("Only training episodes may enter mining")
    def prepare(history, tools):
        visible = [case["messages"][0], *history]
        if observe is not None:
            observe(visible)
        return visible
    fn = engine.evaluate
    scope = dict(fn.__globals__, prepare_messages=prepare, generate=generate or engine.generate)
    return types.FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)(case)


def ledger():
    db = sqlite3.connect(RUN/"mining.sqlite")
    db.execute("""CREATE TABLE IF NOT EXISTS episodes (
        uid TEXT PRIMARY KEY, seq INTEGER UNIQUE NOT NULL, success INTEGER NOT NULL,
        usable INTEGER NOT NULL, tag TEXT NOT NULL, trace BLOB NOT NULL, sha TEXT NOT NULL)""")
    return db


def unpack(blob, sha):
    row = json.loads(gzip.decompress(blob))
    if data_digest(row) != sha:
        raise ValueError("Recorded alpha response was changed")
    return row


def classify(result):
    if result["policy_success"]:
        return "success", False
    flags = result["flags"]
    if not result["decisions"] or "context_overflow_no_truncation" in flags:
        return "context", False
    if any(f.startswith("unobserved_identifier:") for f in flags):
        return "unobserved_id", True
    if result["premature_finish"]:
        return "premature", True
    if any(f in flags for f in ("output_parse_failure","incomplete_final_response")):
        return "broken_output", False
    return "execution", bool(result["missing_gold_ids"] or result["execution_errors"])


def mine(parent, pool):
    """Persist each observed decision, including successful controls, before counting a failure."""
    with closing(ledger()) as db:
        stat = Counter()
        known = set()
        usable = 0
        queue = list(pool)
        for uid, seq, good, tag in db.execute("SELECT uid,seq,usable,tag FROM episodes"):
            if queue[seq] != uid:
                raise ValueError("Training order changed")
            stat[tag] += 1
            known.add(uid)
            usable += good
        remaining = iter((i,u) for i,u in enumerate(queue) if u not in known)
        request = RUN/"more.json"
        goal = read(request)["target_failures"] if request.exists() else 125
        if usable >= goal or len(known)==len(queue):
            return len(known)<len(queue)
        freeze(RUN/"mining-contract.json", {"parent":parent["adapter_sha256"], "source":digest(RUN/"split.json"),
               "engine":bench.EVAL_SHA, "max_tokens":CFG["max_new_tokens"], "seed":42, "temperature":0,
               "tools":"frozen_train", "inference":"live_alpha_no_response_cache"})
        def update(stage):
            status(stage, seen=len(known), eligible=len(pool), failures=len(known)-stat["success"],
                   candidate_failures=usable, target_failures=goal, outcomes=dict(stat))
        update("loading_alpha")
        with serving_parent(parent,1,80), tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine = load_engine(Path(tmp), save_episode_files=False)
            engine.A.port = bench.PORT
            engine.backend.data()
            if engine.A.response_cache:
                raise ValueError("Training inference must not reuse reference responses")
            def solve(uid):
                row = pool[uid]
                case = train_case(row)
                result = evaluate(engine, case)
                if result["id"] != uid or any(d["reused_identical_prompt_response"] for d in result["decisions"]):
                    raise ValueError("Unbound model inference")
                result.update(parent_sha256=parent["adapter_sha256"], row_sha256=data_digest(row))
                return result
            workers = CFG["evaluation_serving"]["workers"]
            pending = {}
            update("mining")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                while True:
                    while len(pending)<workers and usable<goal:
                        item = next(remaining, None)
                        if item is None:
                            break
                        seq, uid = item
                        pending[executor.submit(solve,uid)] = (seq,uid)
                    if not pending:
                        break
                    for task in wait(pending, return_when=FIRST_COMPLETED).done:
                        seq, uid = pending.pop(task)
                        result = task.result()
                        tag, candidate = classify(result)
                        blob = gzip.compress(json.dumps(result,ensure_ascii=False).encode(),compresslevel=2)
                        with db:
                            db.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?,?)",
                                       (uid,seq,int(result["policy_success"]),int(candidate),tag,blob,data_digest(result)))
                        stat[tag] += 1
                        usable += int(candidate)
                        known.add(uid)
                        update("mining")
        update("mined")
        return len(known)<len(queue)
