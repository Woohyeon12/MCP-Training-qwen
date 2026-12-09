# 세 주기의 고정 실험 설계, 학습 데이터 버전과 작업 경로, 문항별 진행 상태를 공유한다.
"""Paths, fixed experiment design and small, persistent records."""
import json
import sqlite3
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from common import CFG, RUN, data_digest, digest, read, utc, write
from retention import owned_path

HOME = RUN / "curriculum"
SOURCE = Path(CFG["source"])
FIRST = "original"
# 최초 실험의 고정 명세. 21~23번을 과거 기록으로 읽을 때 사용한다. 현재 설계는 selection.DESIGN_V2다.
DESIGN = {"cycles": 3, "parameter_trials": 5, "data_trials": 3, "validation_cases": 1500,
          "first_slots": [5, 9, 10, 7, 1], "candidate_slots": [21, 22, 23],
          "selection": ["max_policy_success", "min_premature", "max_strict_success", "retain_incumbent_on_tie"],
          "data_unit": "one training episode with every positively supervised assistant turn",
          "variants": ["요구의 범위·조건 분해", "선행 의존성·실행 순서", "근거 연결·완료 확인"]}


# 이미 고정한 JSON은 값을 대조하고 처음 기록하는 값만 저장한다.
def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError("Previously recorded value changed: " + str(path))
    if not path.exists():
        write(path, value)
    return value


# 주기 번호와 개선안 슬롯 21·22·23을 허용된 데이터 버전 이름으로 변환한다.
def version_name(cycle, slot):
    if cycle in (1, 2, 3) and slot in (30,31,32,33):
        return f"c{cycle:02d}-decision-{slot}"
    if cycle not in (1, 2, 3) or slot not in DESIGN["candidate_slots"]:
        raise ValueError("Unknown data version")
    return f"c{cycle:02d}-v{slot-20}"


# 할당된 GPU 수에 따라 행을 나눈다. 한 장일 때는 해당 워커가 전체 행을 순서대로 받는다.
def worker_rows(rows, rank):
    count = len(CFG["gpu_uuids"])
    if not 0 <= rank < count:
        raise ValueError("Worker rank outside the assigned GPUs")
    return rows[rank::count]


# 원본 학습 풀 또는 이 실험이 소유한 생성 데이터 경로를 반환한다.
def dataset(version):
    if version == FIRST:
        return SOURCE
    slots = [*DESIGN["candidate_slots"],30,31,32,33]
    if version not in {version_name(i,s) for i in (1,2,3) for s in slots}:
        raise ValueError("Unknown dataset")
    return owned_path(RUN, HOME / "data" / version)


# 주기별 생성 프롬프트·결정 기록이 영구 보관되는 경로를 반환한다.
def logdir(cycle):
    return HOME / "prompts" / f"cycle-{cycle:02d}"


# 해당 주기의 임시 측정·생성 DB가 들어갈 소유 경로를 계산한다.
def workspace(cycle):
    return owned_path(RUN, HOME / "staging" / f"cycle-{cycle:02d}")


# 측정·리뷰·버전별 편집 결과를 종류와 문항 ID의 복합 키로 저장하는 SQLite DB를 연다.
def units_db(cycle):
    directory = workspace(cycle)
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "units.sqlite", timeout=90)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS units (kind TEXT, id TEXT, payload TEXT NOT NULL, PRIMARY KEY(kind,id))")
    return db


# 문항 한 건의 결과를 트랜잭션으로 저장한다. 동일 키에 기존 데이터가 있으면 내용이 일치하는지 대조한다.
def put(db, kind, key, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with db:
        db.execute("INSERT OR IGNORE INTO units VALUES(?,?,?)", (kind, key, raw))
        if db.execute("SELECT payload FROM units WHERE kind=? AND id=?", (kind,key)).fetchone()[0] != raw:
            raise ValueError("Different result for the same recorded request")


def first_model_receipt(db, kind, key, value):
    """Concurrent model responses have distinct request IDs. Return the durable winner."""
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with db:
        db.execute("INSERT OR IGNORE INTO units VALUES(?,?,?)", (kind,key,raw))
        chosen = db.execute("SELECT payload FROM units WHERE kind=? AND id=?", (kind,key)).fetchone()[0]
    return json.loads(chosen)


# 학습 메시지 JSONL을 한 문항씩 읽어 큰 풀 전체를 메모리에 올리지 않는다.
def records(folder):
    with (folder / "delivery/train.messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


# 지도 대상으로 표시된 assistant 턴만 골라 메시지 인덱스와 JSON 본문을 반환한다.
def steps(row):
    return [(i, json.loads(row["messages"][i]["content"])) for i in row["supervised_message_indices"]]


# 여러 사용자 메시지가 있으면 순서대로 이어서 OSS에 전달할 질문을 구성한다.
def question_text(row):
    return "\n".join(m["content"] for m in row["messages"] if m["role"]=="user")


# 관측값의 JSON 포인터를 따라가서 지정한 필드나 목록 원소가 실제 반환값에 존재하는지 확인한다.
def pointer(value, path):
    if not path.startswith("/"):
        raise ValueError("Expected a JSON pointer")
    for token in path[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value
