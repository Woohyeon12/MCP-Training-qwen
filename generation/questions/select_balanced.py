"""Select existing variants while balancing base plans and writing profiles within each split."""
import argparse
import hashlib
import itertools
import json
import random
import shutil
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEGACY_POOL = ROOT.parent / "release_v2_100k"


@dataclass
class Edge:
    target: int
    remaining: int
    reverse: int


class Flow:
    def __init__(self, size):
        self.graph = [[] for _ in range(size)]

    def edge(self, start, end, capacity):
        forward = Edge(end, capacity, len(self.graph[end]))
        reverse = Edge(start, 0, len(self.graph[start]))
        self.graph[start].append(forward)
        self.graph[end].append(reverse)
        return forward

    def maxflow(self, source, sink):
        total = 0
        while True:
            levels = [-1] * len(self.graph)
            levels[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge.remaining and levels[edge.target] < 0:
                        levels[edge.target] = levels[node] + 1
                        queue.append(edge.target)
            if levels[sink] < 0:
                return total
            offsets = [0] * len(self.graph)

            def send(node, budget):
                if node == sink:
                    return budget
                while offsets[node] < len(self.graph[node]):
                    edge = self.graph[node][offsets[node]]
                    if edge.remaining and levels[edge.target] == levels[node] + 1:
                        accepted = send(edge.target, min(budget, edge.remaining))
                        if accepted:
                            edge.remaining -= accepted
                            self.graph[edge.target][edge.reverse].remaining += accepted
                            return accepted
                    offsets[node] += 1
                return 0

            while amount := send(source, sum(edge.remaining for edge in self.graph[source])):
                total += amount


def plans(folder, split):
    with (folder / f"{split}.plans.jsonl").open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def quotas(keys, target):
    """Keep any two per-key targets within one example of each other."""
    if not keys or target <= 0:
        raise ValueError("Split targets and the number of strata must be positive")
    each, remainder = divmod(target, len(keys))
    return {name: each + (i < remainder) for i, name in enumerate(keys)}


def variant_profiles(bases, variants, seed):
    from mcp_prompt_profiles import REQUEST_SHAPES, RESULT_SHAPES, VOICES, _stable_seed, compatible_profiles

    orders = {}
    choices = defaultdict(list)
    seen = set()
    for variant in variants:
        item, key = variant["id"], variant["base_plan_id"]
        if item in seen or key not in bases:
            raise ValueError("Duplicated variant or unknown base plan")
        seen.add(item)
        if key not in orders:
            base = {**bases[key], "base_plan_id": key}
            combinations = list(itertools.product(compatible_profiles(base), REQUEST_SHAPES, RESULT_SHAPES, VOICES))
            random.Random(_stable_seed(base, seed)).shuffle(combinations)
            orders[key] = [combo[0]["id"] for combo in combinations]
        order = orders[key]
        profile = order[variant["variant_index"] % len(order)]
        choices[key, profile].append(variant)
    return choices


def cached_questions(folder):
    saved = {}
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_bytes())
            saved[record["id"]] = record
        except (json.JSONDecodeError, KeyError):
            continue
    return saved


def matching_cache(bases, choices, cached, receipt_root, seed):
    if not cached:
        return {}
    from generate_questions import check, normalized_question, requirements
    matches = {}
    for (base_id, profile), variants in choices.items():
        for variant in variants:
            item = variant["id"]
            question = cached.get(item)
            if not question or question.get("profile_id") != profile:
                continue
            full = {**bases[base_id], **variant}
            if (question.get("requirements") == requirements(full) and not check(full, question, seed)
                    and (receipt_root / question["raw_receipt"]).is_file()):
                matches[item] = question, normalized_question(question["question"])
    return matches


def choose(choices, base_quota, profile_quota, cached, used_text):
    chosen = defaultdict(list)
    used = set()
    base_used, profile_used = Counter(), Counter()
    for key, variants in sorted(choices.items()):
        base, profile = key
        for variant in variants:
            item = variant["id"]
            if item not in cached:
                continue
            _, text = cached[item]
            if text in used_text or base_used[base] >= base_quota[base] or profile_used[profile] >= profile_quota[profile]:
                continue
            chosen[key].append(variant)
            used.add(item)
            used_text.add(text)
            base_used[base] += 1
            profile_used[profile] += 1

    bases = {key: i + 1 for i, key in enumerate(base_quota)}
    profiles = {key: len(bases) + i + 1 for i, key in enumerate(profile_quota)}
    sink = len(bases) + len(profiles) + 1
    flow = Flow(sink + 1)
    for key, index in bases.items():
        flow.edge(0, index, base_quota[key] - base_used[key])
    for key, index in profiles.items():
        flow.edge(index, sink, profile_quota[key] - profile_used[key])
    edges = {}
    for key, variants in choices.items():
        base, profile = key
        available = [v for v in variants if v["id"] not in used]
        cap = 4 if profile == "news_validation" else 3
        capacity = min(len(available), max(0, cap - len(chosen[key])))
        edge = flow.edge(bases[base], profiles[profile], capacity)
        edges[key] = edge, capacity, available
    needed = sum(base_quota.values()) - len(used)
    filled = flow.maxflow(0, sink)
    if filled != needed:
        raise ValueError(f"The candidate pool cannot meet the quotas: {filled}/{needed} additional slots")
    selected = []
    counts = Counter()
    for key, (edge, capacity, available) in edges.items():
        group = chosen[key] + available[:capacity - edge.remaining]
        counts[key[1]] += len(group)
        selected.extend(group)
    if counts != Counter(profile_quota) or Counter(r["base_plan_id"] for r in selected) != Counter(base_quota):
        raise ValueError("Selected variants do not meet their assigned quotas")
    return sorted(selected, key=lambda v: (v["base_plan_id"], v["variant_index"])), counts


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases", type=Path, default=ROOT / "private")
    parser.add_argument("--variants", type=Path, default=LEGACY_POOL / "private_100k")
    parser.add_argument("--cache", type=Path, default=LEGACY_POOL / "generation_100k/questions")
    parser.add_argument("--receipts-root", type=Path, default=LEGACY_POOL)
    parser.add_argument("--output", type=Path, default=ROOT / "private_10k")
    parser.add_argument("--generation", type=Path, default=ROOT / "generation_10k")
    parser.add_argument("--report", type=Path, default=ROOT / "selection_10k.json")
    parser.add_argument("--train", type=int, default=8000)
    parser.add_argument("--val", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, help="Defaults to the seed recorded in the prompt profile")
    return parser.parse_args()


def main():
    args = options()
    from mcp_prompt_profiles import GENERATION_SEED, PROFILES

    if args.seed is None:
        args.seed = GENERATION_SEED
    if args.output.resolve() in (args.bases.resolve(), args.variants.resolve()):
        raise ValueError("Choose a separate output directory")
    profiles = [p["id"] for p in PROFILES]
    targets = {"train": args.train, "val": args.val, "test": args.test}
    cached = cached_questions(args.cache)
    existing, chosen, summaries = {}, {}, []
    used_text, all_bases, all_ids = set(), set(), set()
    profile_totals = Counter()
    for split, target in targets.items():
        rows = plans(args.bases, split)
        bases = {r["id"]: r for r in rows}
        if len(bases) != len(rows) or set(bases) & all_bases:
            raise ValueError("Base plans must be unique across splits")
        all_bases.update(bases)
        base_quota = quotas(sorted(bases), target)
        choices = variant_profiles(bases, plans(args.variants, split), args.seed)
        matches = matching_cache(bases, choices, cached, args.receipts_root, args.seed)
        existing.update(matches)
        selected, counts = choose(choices, base_quota, quotas(profiles, target), matches, used_text)
        ids = {r["id"] for r in selected}
        if ids & all_ids:
            raise ValueError("Selected ID appears in more than one split")
        all_ids.update(ids)
        chosen[split] = selected
        profile_totals.update(counts)
        sizes = sorted(set(base_quota.values()))
        summaries.append(dict(split=split, episodes=len(selected), base_plans=len(bases),
            variants_per_base=sizes[0] if len(sizes) == 1 else sizes,
            profiles=dict(counts), source_count=dict(Counter(r["source_count"] for r in selected))))

    args.output.mkdir(parents=True, exist_ok=True)
    for split, selected in chosen.items():
        with (args.output / f"{split}.plans.jsonl").open("w", encoding="utf-8") as out:
            for row in selected:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    for folder in ("raw", "questions"):
        (args.generation / folder).mkdir(parents=True, exist_ok=True)
    reused = set()
    for selected in chosen.values():
        for row in selected:
            item = row["id"]
            if item not in existing:
                continue
            original, text = existing[item]
            if text in reused:
                continue
            reused.add(text)
            source = args.receipts_root / original["raw_receipt"]
            dest = args.generation / "raw" / source.name
            if not dest.exists():
                shutil.copy2(source, dest)
            # Receipt links retain their native relative form for the original release location.
            receipt = dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest.resolve()
            question = {**original, "reused_from": str(args.cache / f"{item}.json"), "raw_receipt": receipt.as_posix()}
            (args.generation / "questions" / f"{item}.json").write_text(
                json.dumps(question, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(targets.values())
    report = dict(target=total, profiles_total={k:profile_totals[k] for k in profiles}, split_targets=targets,
        base_plan_count=len(all_bases), splits=summaries, reused_mechanically_valid_questions=len(reused),
        same_base_plan_stays_in_source_split=True, student_test_500_used_for_training=False,
        scope=f"{total:,} OSS wording variants over {len(all_bases):,} verified plans; not {total:,} independent tool graphs",
        profile_prompt_file_sha256=hashlib.sha256((ROOT / "mcp_prompt_profiles.py").read_bytes()).hexdigest())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
