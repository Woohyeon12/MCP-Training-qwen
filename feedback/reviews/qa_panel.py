"""결과를 보기 전에 정한 학습 표본. 개발용 문항은 중복을 배제하는 데만 사용한다."""
import collections
import gzip
import json
import tempfile
from pathlib import Path

from benchmark1500 import cases
from curriculum import archive
from data import question
from decision_review import revision
from shared import CFG, FIRST, HOME, RUN, SOURCE, data_digest, dataset, digest, freeze, read, records, steps, workspace

TARGET = 100
PROTOCOL = "generalized_review_full_qa_v1"
PANEL_DIR = HOME / "training-panels"
SIMILARITY = 0.80


def stream(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def order_of(parent):
    path = dataset(parent) / "data/train-order.json"
    return read(path if path.is_file() else RUN / "data/train-order.json")


def forbidden(parent):
    ids, questions = set(), set()
    for case in cases():
        ids.add(case["id"])
        questions.add(question({"messages": [{"role": "user", "content": case["question"]}]}))
    with (dataset(parent) / "delivery/val.messages.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            ids.add(row["id"])
            questions.add(question(row))
    return ids, questions


def grams(text):
    return {text[i:i+5] for i in range(max(1, len(text)-4))}


class HeldoutIndex:
    def __init__(self, questions):
        self.questions = set(questions)
        self.sizes = []
        self.index = collections.defaultdict(list)
        for text in sorted(self.questions):
            parts = grams(text)
            for part in parts:
                self.index[part].append(len(self.sizes))
            self.sizes.append(len(parts))

    def overlaps(self, text):
        if text in self.questions:
            return True
        parts = grams(text)
        shared = collections.Counter(i for part in parts for i in self.index.get(part, ()))
        return any(count >= SIMILARITY * (self.sizes[i] + len(parts) - count)
                   for i, count in shared.items())


def priority(cycle, pool, metadata):
    groups = collections.defaultdict(list)
    for key in pool:
        idx = metadata[key]
        groups[(idx["source_count"], idx["graph_family"])].append(key)
    ranked = []
    for keys in groups.values():
        keys.sort(key=lambda k: data_digest([CFG["seed"], cycle, k]))
        ranked.extend(((i + 0.5) / len(keys), data_digest([cycle, key]), key)
                      for i, key in enumerate(keys))
    return [key for _, _, key in sorted(ranked)]


def panel_path(cycle):
    return PANEL_DIR / f"cycle-{cycle:02d}.json"


def read_panel(cycle):
    spec = read(panel_path(cycle))
    entries = spec["cases"]
    if (spec["protocol"] != PROTOCOL or spec["cycle"] != cycle or len(entries) != TARGET
            or len({v["id"] for v in entries}) != TARGET or data_digest(entries) != spec["panel_sha256"]):
        raise ValueError("Training panel has inconsistent membership")
    schedule = HOME / "generalized-qa-schedule.json"
    if schedule.is_file() and read(schedule)["cohort_hashes"].get(str(cycle)) != spec["panel_sha256"]:
        raise ValueError("Panel differs from the pre-feedback commitment")
    return spec


def pin(cycle):
    """고정된 원본 풀과 시드로 층화한다. 이전 주기와 겹치는 ID 및 불완전한 정답은 건너뛴다."""
    from targeted_examples import validate_trace
    from train_replay import load_engine
    if cycle not in (2, 3):
        raise ValueError("Unscheduled training panel")
    if panel_path(cycle).is_file():
        return read_panel(cycle)
    previous = {row["id"] for row in read_panel(cycle - 1)["cases"]} if cycle == 3 else set()
    n = min(CFG["values"]["train_examples"])
    ids = set(order_of(FIRST)[:n])
    meta = {r["id"]: r for r in read(SOURCE / "data/train.index.json")}
    source_sha = read(SOURCE / "data/READY.json")["splits"]["train"]["source_sha256"]
    if digest(SOURCE / "delivery/train.messages.jsonl") != source_sha:
        raise ValueError("Original train source changed")
    excluded, held = forbidden(FIRST)
    index = HeldoutIndex(held)
    counts = collections.Counter()
    pool = {}
    for row in records(SOURCE):
        text = question(row)
        counts[text] += 1
        key = row["id"]
        if (key in ids and key not in excluded and key not in previous and not row.get("masked_assistant_indices")
                and sum(m["role"] == "user" for m in row["messages"]) == 1
                and len(steps(row)) == sum(m["role"] == "assistant" for m in row["messages"])):
            pool[key] = row
    PANEL_DIR.mkdir(exist_ok=True, parents=True)
    selected = []
    exclusions = collections.Counter()
    strata = collections.Counter()
    with tempfile.TemporaryDirectory(dir=PANEL_DIR) as tmp:
        engine = load_engine(Path(tmp))
        for key in priority(cycle, pool, meta):
            row = pool[key]
            text = question(row)
            if counts[text] > 1 or index.overlaps(text):
                exclusions["duplicate_or_near_heldout"] += 1
                continue
            try:
                validate_trace(engine, row)
            except ValueError as exc:
                if str(exc) != "New gold trace failed the real train-split MCP replay":
                    raise
                exclusions["original_gold_replay"] += 1
                continue
            selected.append(dict(id=key, source_sha256=data_digest(row), question_sha256=data_digest(text)))
            strata[f'{meta[key]["source_count"]}/{meta[key]["graph_family"]}'] += 1
            if len(selected) == TARGET:
                break
    if len(selected) != TARGET:
        raise ValueError(f"Independent train panel too small: {len(selected)}/{TARGET}; {dict(exclusions)}")
    spec = dict(protocol=PROTOCOL, cycle=cycle, original_train_sha256=source_sha, seed=CFG["seed"],
                common_fit_pool=n, selector="seeded stratified original train before feedback",
                heldout_jaccard_5gram=SIMILARITY, heldout_question_overlap=0, prior_cycle_overlap=0,
                verified_gold_replays=TARGET, inspected_exclusions=dict(exclusions), strata=dict(strata),
                cases=selected, panel_sha256=data_digest(selected))
    return freeze(panel_path(cycle), spec)


def ensure_sources(cycle, parent):
    from error_structure import enabled
    if enabled(cycle):
        from structure_panel import ensure_sources as select_originals
        return select_originals(cycle,parent)
    from transition_retry import fitted_count
    spec = read_panel(cycle)
    log = revision(cycle)
    stage = workspace(cycle)
    stage.mkdir(exist_ok=True, parents=True)
    n = fitted_count(cycle)
    ids = {item["id"] for item in spec["cases"]}
    eligible = {r["id"]: r for r in records(dataset(parent)) if r["id"] in ids}
    if set(eligible) != ids or not ids <= set(order_of(parent)[:n]):
        raise ValueError("Parent fit and precommitted panel differ")
    rows = []
    for chosen in spec["cases"]:
        row = eligible[chosen["id"]]
        if data_digest(row) != chosen["source_sha256"] or data_digest(question(row)) != chosen["question_sha256"]:
            raise ValueError("Parent modified a precommitted source")
        rows.append({"id": chosen["id"], "row": row, "source_sha256": chosen["source_sha256"]})
    bundle = stage / "decision-cases.jsonl.gz"
    source = log / "full-qa-sources.jsonl.gz"
    for path in (bundle, source):
        if not path.is_file():
            archive(path, rows)
        if stream(path) != rows:
            raise ValueError("Source bundle contains a different cohort")
    freeze(log / "scenarios.json", dict(authoring_protocol=PROTOCOL, target=TARGET, parent=parent, fitted_subset=n,
           panel_sha256=spec["panel_sha256"], cases=spec["cases"], bundle_sha256=digest(bundle),
           archived_sources_sha256=digest(source)))
