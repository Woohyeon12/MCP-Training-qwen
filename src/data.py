# 학습·검증 중복을 검사하고, 후보마다 같은 순서에서 필요한 수만큼 학습 문항을 뽑는다. 실제 학습 드라이버도 이 모듈에서 조립한다.
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common import CFG, RUN, atomic_text, data_digest, digest, read, write

SOURCE = Path(CFG["source"])
DATA = RUN / "data"


# 서비스 수·호출 구조·부모 모드별로 층을 나눈 뒤 시드와 그룹 내 순위로 섞는다. 작은 표본은 큰 표본의 앞부분에 포함된다.
def nested_order(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source_count"], r["graph_family"], r["parent_mode"])].append(r)
    keyed = []
    # 한 문항의 그룹 내 상대 순위를 써서 학습 규모를 줄여도 작은 그룹이 한쪽에 몰리는 현상을 줄인다.
    for group in groups.values():
        group.sort(key=lambda r: data_digest([CFG["seed"], r["id"]]))
        for i, r in enumerate(group):
            keyed.append(((i + 0.5) / len(group), data_digest(["tie", r["id"]]), r["id"]))
    return [v[-1] for v in sorted(keyed)]


# 사용자 질문을 유니코드·공백·대소문자 기준으로 정규화해 분할 간 중복을 찾는다.
def question(record):
    text = "\n".join(m["content"] for m in record["messages"] if m["role"] == "user")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


# 100문항의 기존 단일 행동 진단에서 사용할 시작·중간·종료 턴과 그 시점의 정답 호출을 정한다.
def dev_cases(records, index):
    groups = defaultdict(list)
    for r in records:
        groups[index[r["id"]]["graph_family"]].append(r)
    result = []
    for family in sorted(groups):
        group = sorted(groups[family], key=lambda r: data_digest(["val", r["id"]]))
        middle = [r for r in group if len(r["supervised_message_indices"]) >= 3][:len(group)//2]
        middle_ids = {r["id"] for r in middle}
        final_ids = {r["id"] for r in [r for r in group if r["id"] not in middle_ids][:len(group)//4]}
        for r in group:
            positions = r["supervised_message_indices"]
            stage, j = "initial", 0
            if r["id"] in middle_ids:
                stage = "intermediate"
                j = 1 + int(data_digest(r["id"])[:8], 16) % (len(positions) - 2)
            elif r["id"] in final_ids:
                stage, j = "terminal", len(positions) - 1
            value = json.loads(r["messages"][positions[j]]["content"])["tool_calls"]
            if (stage == "terminal") != (len(value) == 0):
                raise ValueError(f"Unexpected gold decision at {r['id']}")
            result.append({"id":r["id"], "family":family, "stage":stage, "message_index":positions[j],
                           "calls":value, "history_sha256":data_digest(r["messages"][:positions[j]])})
    return sorted(result, key=lambda r: r["id"])


# 원본 토큰·인덱스·메시지 지문과 분할 중복을 검증하고, 고정 학습 순서와 단일 행동 진단 입력을 저장한다.
def prepare_data():
    ready = read(SOURCE / "data/READY.json")
    summaries = {}
    splits = {}
    questions = {}
    for split in ("train", "val"):
        meta = ready["splits"][split]
        for filename, key in [(f"data/{split}.i32","tokens_sha256"),(f"data/{split}.index.json","index_sha256"),
                              (f"delivery/{split}.messages.jsonl","source_sha256")]:
            if digest(SOURCE / filename) != meta[key]:
                raise ValueError("Source checksum mismatch: " + filename)
        index = read(SOURCE / f"data/{split}.index.json")
        with (SOURCE / f"delivery/{split}.messages.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        if [r["id"] for r in index] != [r["id"] for r in records] or len(index) != meta["n"]:
            raise ValueError("Training message/token index disagreement")
        ids = {r["id"] for r in index}
        if len(ids) != len(index):
            raise ValueError("Duplicate episode ID")
        questions[split] = {question(r) for r in records}
        splits[split] = ids
        summaries[split] = {k:meta[k] for k in ("n", "source_sha256","tokens_sha256","index_sha256")}
        if split == "train":
            order = nested_order(index)
            write(DATA / "train-order.json", order)
        else:
            cases = dev_cases(records, {r["id"]:r for r in index})
            if len(cases) != CFG["training_monitor_cases"]:
                raise ValueError("Incomplete evaluation panel")
            write(DATA / "validation.json", cases)
    if splits["train"] & splits["val"] or questions["train"] & questions["val"]:
        raise ValueError("Validation overlap in ID or normalized user question")
    if max(CFG["values"]["train_examples"]) > len(order):
        raise ValueError("Requested sample range exceeds the verified training pool")
    meta = {"source":str(SOURCE), "splits":summaries, "train_order_sha256":data_digest(order),
            "val_cases_sha256":data_digest(cases), "stages":dict(Counter(r["stage"] for r in cases)),
            "shared_questions":0, "shared_ids":0, "test_used":False,
            "selection":"seeded nested, balanced by service count, graph family and training mode"}
    old = DATA / "manifest.json"
    if old.exists() and read(old) != meta:
        raise ValueError("Data changed since the trial series began")
    write(old, meta)
    return meta


# 큰 토큰 파일은 공유하고 선택한 문항의 인덱스만 다시 구성해 학습기가 지정한 N건을 읽게 한다.
def make_view(n):
    target = DATA / f"n-{n}" / "data"
    target.mkdir(parents=True, exist_ok=True)
    ready = read(SOURCE / "data/READY.json")
    rows = {r["id"]:r for r in read(SOURCE / "data/train.index.json")}
    selected = [rows[i] for i in read(DATA / "train-order.json")[:n]]
    if n not in CFG["values"]["train_examples"] or len(selected) != n:
        raise ValueError("Invalid training sample count")
    for name in ("train.i32", "val.i32", "val.index.json"):
        ref = SOURCE / "data" / name
        link = target / name
        if link.is_symlink():
            if link.resolve(strict=True) != ref.resolve(strict=True):
                raise RuntimeError("Unexpected data reference")
        elif link.exists():
            raise RuntimeError("Unexpected data file")
        else:
            link.symlink_to(ref)
    write(target / "train.index.json", selected)
    meta = {"max_length":ready["max_length"], "splits":{
        "train":{"n":n, "tokens":sum(r["length"] for r in selected),
                 "tokens_sha256":ready["splits"]["train"]["tokens_sha256"],
                 "index_sha256":digest(target / "train.index.json"),
                 "graph_family":dict(Counter(r["graph_family"] for r in selected)),
                 "source_count":dict(Counter(r["source_count"] for r in selected)),
                 "parent_mode":dict(Counter(r["parent_mode"] for r in selected))},
        "val":ready["splits"]["val"]}, "backing_token_file":"shared full pool, selected offsets only"}
    write(target / "READY.json", meta)
    return target.parent


# 고정된 원래 학습기에 데이터 경로·에포크·학습률과 저장 방식을 연결한다. 치환 위치와 완성된 Python 구문을 확인한 뒤 실제 실행본을 저장한다.
def build_driver():
    source = SOURCE / "train.py"
    if digest(source) != CFG["source_trainer_sha256"]:
        raise ValueError("Upstream KTL trainer changed")
    original = source.read_text(encoding="utf-8")
    edits = [
        ("ROOT=Path(__file__).resolve().parent", "ROOT=Path(os.environ['KTL_DATA_ROOT'])"),
        ("from unsloth import FastModel", "from common import params_file\nHP = params_file(Path(os.environ['KTL_TRIAL_PARAMETERS']))\nfrom unsloth import FastModel"),
        ("train=Data('train',A.smoke);val=Data('val')",
         "train=Data('train',A.smoke);val=Data('val')\n    assert len(train)==HP['train_examples'] and A.epochs==HP['epochs']"),
        ("learning_rate=2e-5,", "learning_rate=HP['learning_rate'],"),
        ("save_strategy='no' if A.smoke else 'steps',save_steps=50,save_total_limit=2,", "save_strategy='no',"),
        ("metrics=trainer.evaluate();status('completed'", "metrics={};status('completed'"),
    ]
    effective = original
    # 원본 파일의 예상 문구가 달라지면 그대로 덮어쓰지 않고 생성을 중단한다.
    for old, new in edits:
        if effective.count(old) != 1:
            raise ValueError("Trainer integration point changed: " + old)
        effective = effective.replace(old, new)
    compile(effective, "ktl_train.py", "exec")
    target = RUN / "provenance" / "ktl_train.py"
    atomic_text(target, effective)
    return target
