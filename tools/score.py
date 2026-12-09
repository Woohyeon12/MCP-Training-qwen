"""Run the original evidence and execution graders on saved responses, without loading a model."""
import gzip
import json
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from tools import datasets

PANEL = "work/mcp-trajectory-qlora-20261110/evaluation/cases.private.jsonl"
REVIEW = "project/results/practical-v3-20261209/data/"
BASELINE = "project/runs/alpha-grpo-v3-200/baseline.json"
RESPONSES = "project/runs/search-01/round-01/trials/01/policy1500/episodes.jsonl.gz"


def read_rows(root, row):
    with datasets.original(root, row) as src:
        if row["restore"].endswith(".jsonl.gz"):
            with gzip.GzipFile(fileobj=src) as stream:
                yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from (json.loads(line) for line in src if line.strip())


def checked_inputs(root, catalog, names):
    for name in names:
        row = catalog[name]
        with datasets.stored(root, row) as stream:
            if datasets.consume(stream) != (row["stored_sha256"], row["stored_bytes"]):
                raise ValueError(f"Input checksum mismatch: {row['path']}")


def keyed(rows):
    result = {}
    for item in rows:
        key = item["id"]
        if key in result:
            raise ValueError(f"Duplicate case ID {key!r}")
        result[key] = item
    return result


@contextmanager
def graders():
    # The frozen grader expects the catalogue beside benchmark_common and imports it by its native name.
    # A private temp directory makes the public checkout, including a downloaded ZIP, read-only.
    loc = datasets.PUBLIC
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        catalog = loc / datasets.layout()["scoring_catalog"]
        original = Path("/root/swh_works/mcp-tool-policy-study-20261103/release_v1/tool_catalog.json")
        if original.parent.exists() and (not original.is_file() or datasets.sha(original) != datasets.sha(catalog)):
            raise ValueError("The host has a different MCP tool catalogue")
        shutil.copyfile(catalog, root / "tool_catalog.json")
        for module in ("benchmark_common", "evaluation_core"):
            shutil.copyfile(loc / "evaluation/scoring" / (module + ".py"), root / (module + ".py"))
        saved = {n:sys.modules.pop(n, None) for n in ("benchmark_common", "evaluation_core")}
        sys.path.insert(0, str(root))
        try:
            from evaluation_core import grade_policy
            from evaluation.review.constraints import assess
            yield grade_policy, assess
        finally:
            sys.path.remove(str(root))
            for name, module in saved.items():
                sys.modules.pop(name, None)
                if module is not None:
                    sys.modules[name] = module


def replay(package, predictions=None):
    package = package.resolve()
    files = {row["restore"]:row for row in datasets.read_manifest(package) if "restore" in row}
    keys = [PANEL, REVIEW+"test_private.jsonl", REVIEW+"changes.json", BASELINE]
    if predictions is None:
        keys.append(RESPONSES)
    checked_inputs(package, files, keys)
    cases = keyed(read_rows(package, files[PANEL]))
    reviewed = keyed(read_rows(package, files[REVIEW+"test_private.jsonl"]))
    with datasets.original(package, files[REVIEW+"changes.json"]) as f:
        changed = set(keyed(json.load(f)))
    practical = {k for k, r in cases.items() if r["dataset"] == "curated500"}
    if set(reviewed) != practical or not changed <= practical:
        raise ValueError("Corrected labels do not cover the practical panel")
    for key, patch in reviewed.items():
        old = cases[key]
        differs = any(value != old[k] for k, value in patch.items())
        if (differs != (key in changed) or old["initial_observations"] != patch["initial_observations"]
                or [g["output"] for g in old["gold_calls"]] != [g["output"] for g in patch["gold_calls"]]):
            raise ValueError("Case mismatch in the corrected panel")
        cases[key] = {**old, **patch}

    if predictions is None:
        rows = keyed(read_rows(package, files[RESPONSES]))
    else:
        open_predictions = gzip.open if predictions.suffix == ".gz" else open
        with open_predictions(predictions, "rb") as f:
            rows = keyed(json.loads(line) for line in f if line.strip())
    if set(cases) != set(rows):
        raise ValueError("Predictions must contain exactly one saved output per case")

    totals = {name: Counter() for name in ("overall", "practical", "generated")}
    with graders() as (grade, assess):
        for key, case in cases.items():
            result = assess(case, rows[key], grade)
            types = {i["type"] for i in result["issues"]}
            values = dict(n=1, ok=int(result["passed"]), strict=int(result["strict"]),
                          early=int(result["premature"]), missing=int(bool(result["missing"])),
                          forbidden=int("forbidden" in types), duplicate=int("duplicate" in types),
                          dependency=int("dependency" in types))
            for group in ("overall", "practical" if key in practical else "generated"):
                totals[group].update(values)
    if predictions is None:
        with datasets.original(package, files[BASELINE]) as f:
            baseline = json.load(f)["metrics"]
        for key, label in (("overall", "all1500"), ("practical", "practical500"), ("generated", "generated1000")):
            if any(baseline[label][metric] != value for metric, value in totals[key].items()):
                raise ValueError(f"Replayed alpha scores differ in {key}")
    return totals
