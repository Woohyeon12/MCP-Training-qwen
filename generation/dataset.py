"""Freeze observable results, verify split boundaries and replay every reference policy."""

import gzip
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from core.executor import parents as parent_ids
from core.replay import execute
from core.schema import validate
from core.trajectory import instruction, teacher
from serving.evidence import Evidence, Lookup
from serving.indicators import value_selector
from serving.model import complete
from settings import CONFIG, checksum, fingerprint, read, write

PARTS = ("train", "validation", "pool", "unseen", "test")


def cases(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def key(question):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", question)).casefold()


def depth(steps):
    levels = {}
    for i, node in enumerate(steps, 1):
        previous = max((levels[j] for j in parent_ids(node)), default=0)
        levels[i] = previous + int(node["op"] not in {"answer", "clarify"})
    return max(levels.values())


def freeze(question, steps, previous=None):
    """Only read actual source nodes. Store no generated totals or synthetic records."""
    steps = validate({"steps": steps})
    evidence = {}
    with Evidence() as reader:

        def generate(messages, budget):
            opts = read(CONFIG)["serve"]
            return complete(messages, opts["writer"], budget, opts["port"])

        lookup = Lookup(reader, previous, value_selector(question, generate, {}))
        lookup.q.sector_report = steps[-1].get("target") == "company_report"
        indexes = iter((i, node) for i, node in enumerate(steps, 1) if is_source(node))

        def source(signature, normalized, parents):
            n, _ = next(indexes)
            rows = lookup(n, normalized, parents)
            if not rows or lookup.q.warnings or lookup.q.omissions:
                raise ValueError("Unconfirmed query scope or missing evidence")
            # Keep identifiers and short fields only. Full text stays in SQLite.
            trimmed = [
                {k: v for k, v in row.items() if k not in {"body", "abstract", "content"}}
                for row in rows
            ]
            evidence[signature] = trimmed
            return trimmed

        gold = execute(steps, source)
    return dict(
        question=question,
        nodes=steps,
        evidence=evidence,
        gold=gold,
        depth=depth(steps),
        **({"context": previous} if previous else {}),
    )


def is_source(step):
    from core.schema import COMPUTE

    return step["op"] not in COMPUTE | {"answer", "clarify", "summary"}


def check_mix(data, part, cfg):
    expected = cfg["sizes"][part]
    if len(data) != expected:
        raise ValueError(f"{part}: expected {expected}, got {len(data)}")
    if part in {"train", "validation", "pool"}:
        base = sum(sum(x) for x in cfg["by_depth"].values())
        observed = Counter((r["stratum"], r["depth"]) for r in data)
        target = Counter(
            {
                (name, i): v * expected / base
                for name, row in cfg["by_depth"].items()
                for i, v in enumerate(row)
            }
        )
        if target != observed:
            raise ValueError(
                f"{part}: depth and stratum counts differ: {target - observed} / {observed - target}"
            )


def audit(root, locked, cfg):
    """Validate test integrity without exposing any test inputs to the optimizer or teacher."""
    seen = set()
    ids = set()
    info = {}
    for part in PARTS:
        path = Path(locked) if part == "test" else root / f"{part}.json.gz"
        data = cases(path)
        check_mix(data, part, cfg)
        actions = Counter()
        turns = 0
        for case in data:
            q = key(case["question"])
            uid = case["id"]
            if not q or q in seen or uid in ids:
                raise ValueError(f"Blank or repeated question or ID at {uid}")
            if uid.startswith("pool-mcp-") != (part == "pool"):
                raise ValueError(f"Pool partition mismatch at {uid}")
            ids.add(uid)
            seen.add(q)
            if depth(case["nodes"]) != case["depth"]:
                raise ValueError(f"Incorrect dependency depth for {uid}")
            history = teacher(case)
            turns += sum(m["role"] == "assistant" for m in history)
            actions.update(n["op"] for n in case["nodes"])
        if part == "train":
            structures = {tuple((n["op"], tuple(parent_ids(n))) for n in item["nodes"]) for item in data}
            sectors = sum(any("sector" in n for n in item["nodes"]) for item in data)
            if (
                len(structures) < cfg["diversity"]["minimum_graphs"]
                or sectors < len(data) * cfg["diversity"]["sector_share"]
            ):
                raise ValueError("Training plan diversity or sector coverage below minimum")
        info[part] = {
            "count": len(data),
            "turns": turns,
            "actions": dict(actions),
            "sha256": checksum(path),
        }
    return {"parts": info, "instruction": fingerprint(instruction())}


def seal(root, locked, cfg):
    report = audit(root, locked, cfg)
    write(root / "manifest.json", report)
    return report
