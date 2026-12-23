"""Build private splits from approved topic briefs or pre-reviewed pairs."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from core.operations import BUSINESS
from core.planner import GUIDE
from core.replay import execute_one
from core.schema import FIELDS, validate
from core.trajectory import compact, teacher
from generation.dataset import PARTS, cases, check_mix, freeze, key, seal
from generation.teacher import generate
from serving.verify import validate_plan
from settings import EXECUTION, HOME, fingerprint


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def patterns(journal):
    """Only aggregate error classes from training-pool predictions may influence authoring."""
    totals = Counter()
    if journal:
        for row in lines(journal):
            if not row["id"].startswith("pool-mcp-"):
                raise ValueError("Training pool predictions only")
            for name, count in row["errors"].items():
                if name in {"omission", "dependency", "arguments", "complex"} and type(count) is int:
                    totals[name] += count
    return dict(totals)


def instructions():
    guide = (HOME / "prompts/author.txt").read_text("utf8").strip()
    return GUIDE + "\n허용 도구 " + compact(FIELDS) + "\n기업 지표 " + compact(BUSINESS) + "\n" + guide


def create(spec, uid, previous, stats, cfg, seen):
    opts = cfg["generation"]
    info = {"stratum": spec["stratum"], "depth": spec["depth"], "brief": spec.get("brief", "")}
    if previous:
        info["previous_columns"] = list(previous["rows"][0])
    if spec["split"] in {"train", "pool"} and spec["stratum"] == "correction":
        info["observed_errors"] = stats
    reviewed = "steps" in spec
    if not reviewed and not info["brief"]:
        raise ValueError("Expected a topic brief or a reviewed pair")
    for attempt in range(1 if reviewed else opts["retries"]):
        if reviewed:
            draft = {"q": spec["question"], "steps": spec["steps"]}
            event = {"source": "reviewed"}
        else:
            job = {
                "id": uid,
                "instructions": instructions(),
                "model": opts["model"],
                "brief": compact(info),
                "seed": int(fingerprint([cfg["seed"], uid, attempt])[:8], 16),
            }
            event = generate(job, opts)
            draft = event.pop("draft", {})
        try:
            q = draft["q"].strip()
            if not q or len(q) > EXECUTION["max_question_chars"] or key(q) in seen:
                raise ValueError("Duplicate or empty question")
            steps = validate({"steps": draft["steps"]})
            if bool(previous) != any(s["op"] == "previous" for s in steps):
                raise ValueError("Unbound previous result")
            validate_plan(q, steps, previous)
            row = freeze(q, steps, previous)
            if row["depth"] != spec["depth"]:
                raise ValueError(f"Expected depth {spec['depth']}, observed {row['depth']}")
            row.update(id=uid, stratum=spec["stratum"], author=event)
            teacher(row)
            return row
        except (ValueError, AttributeError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
            if reviewed or attempt + 1 == opts["retries"]:
                raise ValueError(f"Rejected {uid}: {exc}") from exc
            info["retry"] = str(exc)[:140]


def prior_result(setup):
    if not setup:
        return None
    if any(node["op"] in {"answer", "clarify", "summary", "previous"} for node in setup):
        raise ValueError("Follow-up context must come from a query table")
    context = freeze("context", setup)
    tables, keys = {}, {}
    for n, step in enumerate(context["nodes"], 1):
        keys[n], tables[n] = execute_one(step, tables, keys, lambda sig, *_: context["evidence"][sig])
    return {"rows": tables[len(tables)], "sources": []}


def build(specs, root, locked, cfg, feedback=None):
    """Keep the test panel outside authoring. Check its normalized question hashes for duplicates."""
    batches = defaultdict(list)
    for row in lines(specs):
        if row["split"] not in PARTS[:-1]:
            raise ValueError("The test panel is supplied separately")
        batches[row["split"]].append(row)
    for part in PARTS[:-1]:
        check_mix(batches[part], part, cfg)
    seen = {key(x["question"]) for x in cases(locked)}
    stats = patterns(feedback)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Choose a new dataset directory")
    stamp = fingerprint([cfg, stats, instructions()])
    for part in PARTS[:-1]:
        output = []
        journal = root / f"{part}.pending.jsonl"
        if journal.exists():
            with journal.open("rb+") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.truncate(stream.tell() - len(line))
                        break
                    record = json.loads(line)
                    if len(output) >= len(batches[part]) or record["tag"] != fingerprint(
                        [stamp, batches[part][len(output)]]
                    ):
                        raise ValueError("Generation inputs changed. Use a new directory")
                    row = record["case"]
                    if key(row["question"]) in seen:
                        raise ValueError("Duplicate in journal")
                    output.append(row)
                    seen.add(key(row["question"]))
        for i, spec in enumerate(batches[part][len(output) :], len(output) + 1):
            uid = f"{part}-mcp-{i:05d}"
            previous = prior_result(spec.get("setup"))
            row = create(spec, uid, previous, stats, cfg, seen)
            with journal.open("at", encoding="utf8") as stream:
                stream.write(compact({"tag": fingerprint([stamp, spec]), "case": row}) + "\n")
            if key(row["question"]) in seen:
                raise ValueError(f"Duplicate at {uid}")
            seen.add(key(row["question"]))
            output.append(row)
        with gzip.open(root / f"{part}.json.gz", "wt", encoding="utf8") as stream:
            json.dump(output, stream, ensure_ascii=False, allow_nan=False)
    result = seal(root, locked, cfg)
    for part in PARTS[:-1]:
        (root / f"{part}.pending.jsonl").unlink(missing_ok=True)
    return result
