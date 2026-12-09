"""각 주기의 실제 시작 어댑터로 풀어 본 train 오답만 선별한다. 평가 결과는 읽지 않는다."""
import gzip
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice, zip_longest

import benchmark1500 as bench
from balanced_tasks import Sources, Unavailable
from common import CFG, GRPO_CYCLE, GRPO_HOME, ROOT, RUN, data_digest, digest, read
from data import question
from grpo_retry import evidence_point
from error_correction import Skip, bind, replay
from error_mining import classify, eligible, evaluate, status, unpack
from omission_data import conditional_evidence
from process_rewards import HP, require, reward
from process_rollout import RECOVERY
from qa_panel import HeldoutIndex, forbidden
from sequential_trials import serving_parent
from shared import freeze, steps
from train_replay import train_case

SEED_RUN = ROOT/"runs/alpha-process-grpo-100"
TARGET = HP["questions"]
CYCLES = 10
# 원본과 저장된 학습용 질문이 부족할 때만 같은 train 스냅샷에서 새 조건을 구성한다.
# 난이도, 분기 수, 비교 기준을 달리하고 결과는 반드시 실제 모델로 확인한다.
DESIGNS = ("entity-4","sibling-3","filter-5","article-4","omission-1","pair-4",
           "rank-4","period-2","entity-3","document-5","sibling-4","filter-1",
           "article-5","pair-3","rank-3","omission-4","gate-3","entity-2",
           "sibling-2","period-1","filter-3","gate-4","document-3","article-3")


def folder(i):
    return GRPO_HOME/f"grpo-cycle-{i:02d}" if i else SEED_RUN


def fingerprint(row):
    """원문 표기나 호출 순서만 달리 한 동일 과제까지 중복으로 처리한다."""
    case = train_case(row)
    calls = sorted(data_digest([g["name"],g["arguments"]]) for g in case["gold_calls"])
    return dict(id=row["id"], family=row.get("parent_uid",row["id"]),
                text=data_digest(question(row)), actions=data_digest(calls))


class Distinct:
    def __init__(self, prior=()):
        self.ids, self.qs, self.actions = set(), set(), set()
        for item in prior:
            self.ids.update((item["id"],item["family"]))
            self.qs.add(item["text"])
            self.actions.add(item["actions"])

    def add(self, item):
        ids = {item["id"],item["family"]}
        if self.ids & ids or item["text"] in self.qs or item["actions"] in self.actions:
            return False
        self.ids.update(ids)
        self.qs.add(item["text"])
        self.actions.add(item["actions"])
        return True


def load_pool():
    """옛 기록에서는 질문과 기준 MCP 경로만 읽는다. 과거 모델의 정오·진단은 가져오지 않는다."""
    pool = eligible()
    reserve = read(RECOVERY/"holdout.json")
    reserved = set(reserve["ids"])
    require(len(reserved)==100 and all(data_digest(pool[i])==reserve["row_digests"][i] for i in reserved),
            "Reserved questions changed")
    banned, texts = forbidden("original")
    blocked = banned | reserved
    held = HeldoutIndex(texts | {question(pool[i]) for i in reserved})
    source = RECOVERY/"mining.sqlite"
    require(not any(source.with_name(source.name+s).exists() for s in ("-wal","-journal")), "Source is live")
    with closing(sqlite3.connect(source.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        for uid,raw,sha in db.execute("SELECT uid,raw,reference FROM sources WHERE raw IS NOT NULL ORDER BY uid"):
            row = unpack(raw, sha)
            require(row["id"]==uid and (uid not in pool or data_digest(pool[uid])==sha), "Changed training row")
            pool[uid] = row
    seed = read(SEED_RUN/"selection.json")
    require(len(set(seed["ids"]))==TARGET and all(data_digest(pool[i])==seed["source_sha256"][i]
            for i in seed["ids"]), "Initial GRPO cohort changed")
    records = [fingerprint(pool[i]) for i in seed["ids"]]
    for i in range(1,GRPO_CYCLE):
        prev = folder(i)
        selection = read(prev/"selection.json")
        require(digest(prev/"selection.json")==read(prev/"sealed.json")["selection_sha256"]
                and len(selection["fingerprints"])==TARGET, "Unsealed previous selection")
        records.extend(selection["fingerprints"])
    return pool, blocked, held, records


def admissible(row, blocked, held):
    lineage = {row["id"],row.get("parent_uid",row["id"]),*row.get("source_train_ids",[])}
    return (not blocked.intersection(lineage) and not row.get("masked_assistant_indices")
            and sum(m["role"]=="user" for m in row["messages"])==1 and bool(question(row))
            and not held.overlaps(question(row)))


def source_partition(uid):
    # 기존 후보는 한 주기에만 배정한다. 정오와 무관한 분할이라 과거 오답을 정답지처럼 쓸 수 없다.
    return 1 + int(data_digest(["train-shard",42,uid])[:12],16) % CYCLES


def candidates(engine, pool, blocked, held, prior):
    seen = Distinct(prior)
    def accept(row, origin):
        if admissible(row,blocked,held) and seen.add(fingerprint(row)):
            return row,origin
    raw, archived = [], []
    for uid,row in pool.items():
        if source_partition(uid)!=GRPO_CYCLE or uid in seen.ids:
            continue
        (archived if row.get("balanced_source") or not uid.startswith("SCALE") else raw).append(uid)
    # 교차 배치. 조건·조회가 많은 원본부터 실행하되 과거 정오 점수는 사용하지 않는다.
    archived.sort(key=lambda x:data_digest(["archive",GRPO_CYCLE,x]))
    for pair in zip_longest(raw,archived):
        for uid,origin in zip(pair,("original","archive")):
            if uid:
                item = accept(pool[uid],origin)
                if item:
                    yield item
    yield from supplements(engine,pool,blocked,held,seen)


def supplements(engine,pool,blocked,held,seen):
    from balanced_extra import probe
    from balanced_gate import build
    src = Sources(engine,{k:r for k,r in pool.items() if k not in blocked})
    src.held = held
    src.exclude = blocked
    for j in range(12000):
        label = DESIGNS[j % len(DESIGNS)]
        method = label.split("-")[0]
        # 서로 다른 주기의 조건열을 분리한다. 답지·관측값은 동결 train 도구가 계산한다.
        index = 100000*GRPO_CYCLE + j//len(DESIGNS)
        try:
            if method in ("gate","pair"):
                row = build(src,label,index)
            elif method in ("article","rank","period","sibling"):
                row = probe(src,label,index)
            else:
                row = src.probe(label,index)
        except Unavailable:
            continue
        if row["id"] not in pool and admissible(row,blocked,held) and seen.add(fingerprint(row)):
            yield row,"fresh_train"


def evidence(engine, row, trace, parent):
    """학습 전에 실패 당시 관측값·모델 해시를 복원하고 정답 실행의 도달 가능성을 검증한다."""
    case,inputs = bind(engine,row,trace,parent)
    history = steps(row)
    plan = history[0][1]["plan"]
    if case["reference_without_call"]:
        waivers = conditional_evidence(row)
        if not waivers or {u[0] for u in waivers}!=set(case["reference_without_call"]):
            raise Skip("invalid conditional exemption")
    original,_ = replay(engine,case,[row["messages"][i]["content"] for i,_ in history])
    if not original["strict_execution_success"] or not original["decisions"]:
        raise Skip("invalid reference")
    try:
        score = reward(case,original,engine.grade_policy.__globals__["coverage"],plan)
    except ValueError as exc:
        raise Skip("unscorable reference") from exc
    if not score["completed"]:
        raise Skip("reference cannot complete")
    return case,plan,data_digest(row),trace,evidence_point(engine,case,trace,plan,inputs)


def outcome(trace,uid):
    require(trace["id"]==uid and not any(d["reused_identical_prompt_response"] for d in trace["decisions"]),
            "Cached or misbound train prediction")
    if (not trace["decisions"] or "context_overflow_no_truncation" in trace["flags"]
            or any(d["finish_reason"]!="stop" for d in trace["decisions"])):
        return "limit"
    return "success" if trace["policy_success"] else "failure"


def diagnose(engine, row, parent):
    # 여기서만 현재 정책을 temperature=0으로 실행한다. 재생은 정오 근거 검산에만 사용한다.
    trace = evaluate(engine,train_case(row))
    verdict = outcome(trace,row["id"])
    if verdict!="failure":
        return verdict, None, None
    trace.update(parent_sha256=parent["adapter_sha256"],row_sha256=data_digest(row))
    try:
        evidence(engine,row,trace,parent)
    except (Skip,KeyError,IndexError,TypeError):
        return "unverified", None, None
    data = {"row":row,"trace":trace}
    blob = gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),compresslevel=2)
    return classify(trace)[0],blob,data_digest(data)


def screen(engine, db, source, parent):
    """단일 모델로 새 오답 100개를 채운다. 묶음 안의 완료 순서는 선발에 영향을 주지 않는다."""
    rows = {seq:(uid,sha,origin,tag,ok) for seq,uid,sha,origin,tag,ok in db.execute(
        "SELECT seq,uid,source,origin,tag,payload IS NOT NULL FROM attempts")}
    workers = CFG["evaluation_serving"]["workers"]
    counts = Counter(v[3] for v in rows.values())
    found = sum(v[4] for v in rows.values())
    if found>=TARGET:
        return
    def report(phase):
        status(phase,cycle=GRPO_CYCLE,seen=sum(counts.values()),verified_errors=found,
               target=TARGET,by_outcome=dict(counts),parent=parent["adapter_sha256"])
    report("loading_mining_policy")
    queue = enumerate(source)
    with serving_parent(parent,1,79), ThreadPoolExecutor(max_workers=workers) as executor:
        while found<TARGET:
            window = list(islice(queue,workers*2))
            require(window, f"Only {found} verified new failures, refusing padding")
            pending = {}
            for seq,(row,origin) in window:
                uid,sha = row["id"],data_digest(row)
                if seq in rows:
                    require(rows[seq][:3]==(uid,sha,origin), "Candidate order changed on resume")
                    continue
                pending[executor.submit(diagnose,engine,row,parent)] = (seq,uid,sha,origin)
            # 실행은 병렬로, 커밋은 후보 순서대로 한다. 중간 재시작 시에도 똑같은 첫 100건을 선발한다.
            for job in pending:
                key = pending[job]
                tag,blob,sha = job.result()
                with db:
                    db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?)",(*key,tag,blob,sha))
                counts[tag]+=1
                found+=int(blob is not None)
                report("mining_train_errors")
    report("checking_train_errors")


def mine(engine,parent):
    require(1<=GRPO_CYCLE<=CYCLES and RUN==folder(GRPO_CYCLE) and engine.backend.SPLIT=="train"
            and not engine.A.response_cache, "Wrong mining context")
    engine.A.port = bench.PORT
    pool, blocked, held, prior = load_pool()
    proof = freeze(RUN/"mining-contract.json",dict(policy=parent["adapter_sha256"],cycle=GRPO_CYCLE,
        experiment=digest(RUN/"experiment.json"),split=digest(RUN/"split.json"),prior=data_digest(prior),
        reserve=digest(RECOVERY/"holdout.json"),temperature=0,seed=42,target=TARGET))
    with closing(sqlite3.connect(RUN/"mining.sqlite")) as db:
        db.executescript("""CREATE TABLE IF NOT EXISTS attempts(
            seq INTEGER PRIMARY KEY,uid TEXT UNIQUE,source TEXT,origin TEXT,tag TEXT,payload BLOB,sha TEXT);
            CREATE TABLE IF NOT EXISTS identity(contract TEXT PRIMARY KEY);""")
        with db:
            db.execute("INSERT OR IGNORE INTO identity VALUES(?)",(data_digest(proof),))
        require(db.execute("SELECT contract FROM identity").fetchall()==[(data_digest(proof),)], "Mixed mining policies")
        screen(engine,db,candidates(engine,pool,blocked,held,prior),parent)
        chosen,prints,origins,errors,trace_shas = {},[],Counter(),Counter(),{}
        distinct = Distinct(prior)
        for uid,source,origin,tag,payload,sha in db.execute(
                "SELECT uid,source,origin,tag,payload,sha FROM attempts WHERE payload IS NOT NULL ORDER BY seq LIMIT ?",
                (TARGET,)):
            obj = unpack(payload,sha)
            row,trace = obj["row"],obj["trace"]
            fp = fingerprint(row)
            require(uid==row["id"] and source==data_digest(row) and distinct.add(fp)
                    and outcome(trace,uid)=="failure" and admissible(row,blocked,held), "Unsafe feedback row")
            chosen[uid] = evidence(engine,row,trace,parent)
            prints.append(fp)
            origins[origin]+=1
            errors[tag]+=1
            trace_shas[uid]=data_digest(trace)
        require(len(chosen)==TARGET, "Incomplete new train-failure set")
        observed = db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    ids = sorted(chosen,key=lambda uid:data_digest([42,GRPO_CYCLE,"train",uid]))
    selection = freeze(RUN/"selection.json",dict(mode="fresh_current_parent_errors_only",n=TARGET,ids=ids,
        reviewed_parent=parent["adapter_sha256"],screened=observed,errors=TARGET,controls=0,
        fingerprints=prints,trace_sha256=trace_shas,source_sha256={k:v[2] for k,v in chosen.items()},
        pivots={u:r[4] for u,r in chosen.items()},by_failure_turn=dict(Counter(str(r[4]["turn"]+1) for r in chosen.values())),
        by_cause=dict(Counter(r[4]["reason"] for r in chosen.values())),by_origin=dict(origins),by_error=dict(errors),long=sum(len(v[0]["gold_calls"])>=7 for v in chosen.values()),
        evaluation_overlap=0,reserved_overlap=0,previous_training_overlap=0,teacher_actions_used=0))
    return selection,chosen
