# 실험 설정을 읽고 데이터와 파일의 지문을 계산한다. 결과는 임시 파일을 거쳐 교체하므로 재개 시 반쪽짜리 JSON을 읽을 가능성을 줄인다.
import ast
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP_MODE = os.environ.get("KTL_THREE_SHOT_RUN", "")
FOLLOWUP = FOLLOWUP_MODE in ("1", "alpha", "omission","omission_lr","sequential","error_turn","balanced","adaptive","recovery","process_grpo")
REVIEW_CYCLE = int(os.environ.get("KTL_REVIEW_CYCLE","1")) if FOLLOWUP_MODE=="adaptive" else 1
if REVIEW_CYCLE < 1:
    raise ValueError("Review cycle is one-based")
REVIEW_ROOT = ROOT / "runs/alpha-adaptive-turn-100"
RUN = ROOT / "runs" / {"1":"three-shot-cot-100","alpha":"three-shot-cot-100-alpha",
                       "omission":"omission-feedback-100","omission_lr":"omission-feedback-lr2e-6",
                       "sequential":"feedback-sequential-01","error_turn":"alpha-error-turn-100",
                       "balanced":"alpha-balanced-turn-100",
                       "recovery":"alpha-recovery-turn-100",
                       "process_grpo":"alpha-process-grpo-100",
                       "adaptive":f"alpha-adaptive-turn-100/cycle-{REVIEW_CYCLE:02d}"}.get(FOLLOWUP_MODE,"search-01")
# 후속 GRPO는 주기마다 새 프로세스로 시작한다. 종전 단일 실험의 경로와 컨테이너는 그대로 둔다.
GRPO_HOME = ROOT / "runs/alpha-grpo-retry-10"
GRPO_CYCLE = 0
if os.environ.get("KTL_GRPO_CHAIN") == "1":
    GRPO_CYCLE = int(os.environ.get("KTL_GRPO_CYCLE", "0"))
    if FOLLOWUP_MODE != "process_grpo" or not 0 <= GRPO_CYCLE <= 10:
        raise ValueError("Invalid GRPO campaign mode or cycle")
    RUN = GRPO_HOME / f"grpo-cycle-{GRPO_CYCLE:02d}" if GRPO_CYCLE else GRPO_HOME
FEEDBACK_CYCLE = int(os.environ.get("KTL_FEEDBACK_CYCLE", "1")) if FOLLOWUP_MODE == "alpha" else 1
if FEEDBACK_CYCLE not in (1, 2, 3):
    raise ValueError("Unknown feedback cycle")
CAMPAIGN = RUN / "feedback-cycles"
def feedback_area(cycle):
    return RUN if cycle == 1 else CAMPAIGN / f"cycle-{cycle:02d}"

FEEDBACK_AREA = feedback_area(FEEDBACK_CYCLE)


# UTF-8로 저장한 설정·결과 JSON 한 건을 읽는다.
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


CFG = read(ROOT / "config" / "experiment.json")
if FOLLOWUP:
    CFG["docker_container"] += {"alpha":"-alpha-3shot","1":"-3shot","omission":"-omission","omission_lr":"-omission-lr",
                                "sequential":"-sequential","error_turn":"-error-turn","balanced":"-balanced",
                                "recovery":"-recovery-100",
                                "process_grpo":"-process-grpo-100",
                                "adaptive":"-adaptive-"+str(int(os.environ.get("KTL_REVIEW_COUNT","1")))}[FOLLOWUP_MODE]
FIELDS = tuple(CFG["values"])

if os.environ.get("KTL_GRPO_CHAIN") == "1":
    CFG["docker_container"] += "-retry-10"


# 호스트 시간대가 달라도 실행 기록을 비교할 수 있게 UTC 시각을 기록한다.
def utc():
    return datetime.now(timezone.utc).isoformat()


# 목적 파일과 같은 디렉터리에 쓴 뒤 동기화하고 이름을 교체한다.
def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name + "-", delete=False) as out:
        try:
            out.write(value)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            Path(out.name).unlink(missing_ok=True)
            raise
    os.replace(out.name, path)


# NaN을 거부하고 한국어를 보존한 JSON을 원자적으로 저장한다.
def write(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


# 큰 파일은 나눠 읽어 전체 파일의 SHA-256을 계산한다.
def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


# 객체의 키 순서를 고정하고 직렬화해 같은 설정이나 문항을 같은 해시로 식별한다.
def data_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


# 파라미터 파일을 실행하지 않고 구문 트리에서 숫자 대입만 읽는다. 세 항목의 자료형·허용값·중복을 검사한다.
def params_file(path):
    values = {}
    for stmt in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise ValueError("Unexpected statement in training parameters")
        key = stmt.targets[0].id
        if key in values or key not in FIELDS:
            raise ValueError("Unexpected or repeated parameter")
        value = ast.literal_eval(stmt.value)
        if type(value) is not type(CFG["values"][key][0]) or value not in CFG["values"][key]:
            raise ValueError(f"Invalid {key}: {value!r}")
        values[key] = value
    if set(values) != set(FIELDS):
        raise ValueError("Missing training parameter")
    return {key: values[key] for key in FIELDS}


# 검증된 설정 세 개를 고정된 순서의 Python 대입문으로 쓴다. 이 텍스트가 후보별 변경 내역의 원본이다.
def params_text(values):
    return "".join(f"{key} = {values[key]!r}\n" for key in FIELDS)


# 주기 번호를 두 자리로 맞춰 실행 기록 위치를 구한다.
def round_dir(number):
    return RUN / f"round-{number:02d}"


# 해당 주기 아래에서 후보 번호에 대응하는 trials 하위 폴더를 찾는다.
def trial_dir(folder, slot):
    return folder / "trials" / f"{slot:02d}"
