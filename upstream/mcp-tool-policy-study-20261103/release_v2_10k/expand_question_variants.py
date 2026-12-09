"""Expand fixed, verified plans into diverse wording variants without changing gold calls."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from mcp_prompt_profiles import profile_for


ROOT = Path(__file__).resolve().parent
DEFAULT_SPLIT_WEIGHTS = {"train": 0.80, "val": 0.10, "test": 0.10}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_targets(total: int, splits: tuple[str, ...]) -> dict[str, int]:
    if total < len(splits):
        raise ValueError("target_must_cover_each_split")
    weights = {split: DEFAULT_SPLIT_WEIGHTS[split] for split in splits}
    targets = {split: int(total * weight) for split, weight in weights.items()}
    remainder = total - sum(targets.values())
    order = sorted(splits, key=lambda split: hashlib.sha256((str(total) + split).encode()).digest())
    for index in range(remainder):
        targets[order[index % len(order)]] += 1
    return targets


def variant_id(seed: int, split: str, base_id: str, index: int) -> str:
    digest = hashlib.sha256(f"{seed}:{split}:{base_id}:{index}".encode()).hexdigest()[:20]
    return "Q-" + digest


def expand_split(
    rows: list[dict[str, Any]], split: str, target: int, seed: int,
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError(f"empty_source_split:{split}")
    quotient, remainder = divmod(target, len(rows))
    # Remainder allocation is stable and evenly spread over the original plans.
    order = sorted(range(len(rows)), key=lambda index: hashlib.sha256(f"{seed}:{split}:{rows[index]['id']}".encode()).digest())
    extras = set(order[:remainder])
    expanded: list[dict[str, Any]] = []
    for row_index, source in enumerate(rows):
        copies = quotient + int(row_index in extras)
        base_id = str(source["id"])
        for index in range(copies):
            # Keep only variant metadata here. Gold nodes and tool outputs stay
            # in the 1,200-plan source files and are joined by base_plan_id.
            expanded.append({
                "id": variant_id(seed, split, base_id, index),
                "base_plan_id": base_id,
                "variant_index": index,
                "variant_seed": seed,
                "split": split,
                "source_count": source["source_count"],
                "graph_family": source["graph_family"],
                "max_depth": source["max_depth"],
                "max_parallel_width": source["max_parallel_width"],
            })
    return expanded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=100_000, help="total question variants across train/val/test")
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--source-dir", default="private")
    parser.add_argument("--output-dir", default="private_100k")
    args = parser.parse_args()
    source_dir = ROOT / args.source_dir
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = ("train", "val", "test")
    targets = split_targets(args.target, splits)
    reports = []
    profile_counts: collections.Counter[str] = collections.Counter()
    combo_counts: collections.Counter[str] = collections.Counter()
    field_counts: collections.Counter[str] = collections.Counter()
    sector_counts: collections.Counter[str] = collections.Counter()
    for split in splits:
        base = read_jsonl(source_dir / f"{split}.plans.jsonl")
        base_by_id = {row["id"]: row for row in base}
        variants = expand_split(base, split, targets[split], args.seed)
        path = output_dir / f"{split}.plans.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in variants), encoding="utf-8")
        source_distribution = collections.Counter(str(row["source_count"]) for row in variants)
        graph_distribution = collections.Counter(str(row["graph_family"]) for row in variants)
        for row in variants:
            full_row = {**base_by_id[row["base_plan_id"]], **row}
            combo = profile_for(full_row, args.seed)
            profile_counts[combo["profile_id"]] += 1
            combo_counts[combo["combo_id"]] += 1
            field_counts[combo["field_context"]] += 1
            sector_counts[combo["sector"]] += 1
        reports.append({
            "split": split,
            "source_plans": len(base),
            "expanded_variants": len(variants),
            "source_count_distribution": dict(sorted(source_distribution.items())),
            "graph_family_distribution": dict(sorted(graph_distribution.items())),
            "variants_per_source_min": min(collections.Counter(row["base_plan_id"] for row in variants).values()),
            "variants_per_source_max": max(collections.Counter(row["base_plan_id"] for row in variants).values()),
            "file": str(path.relative_to(ROOT)),
        })
    report = {
        "schema": "mcp_question_variant_expansion/v1",
        "seed": args.seed,
        "target": args.target,
        "actual": sum(item["expanded_variants"] for item in reports),
        "split_targets": targets,
        "profile_distribution": dict(sorted(profile_counts.items())),
        "profile_combination_count": len(combo_counts),
        "combination_distribution": dict(sorted(combo_counts.items())),
        "field_context_distribution": dict(sorted(field_counts.items())),
        "explicit_sector_context_distribution": dict(sorted(sector_counts.items())),
        "plan_semantics": "Each variant retains its source plan, tool DAG, arguments, evidence, and answer key; only question-purpose and wording combinations vary.",
        "splits": reports,
    }
    (output_dir / "expansion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
