"""Training-only failure mining, live policy sampling, validation and a separate locked test."""

import json
from pathlib import Path

from evaluation.metrics import compare, gate
from evaluation.runner import evaluate
from generation.dataset import cases as read_cases
from settings import checksum, fingerprint, read, write
from training.cycles import run_cycles, validate_schedule, verify_adapter
from training.optimizer import update
from training.reward import probe, select
from training.rollouts import TrajectoryActor, response


def mine(actor, pool, run, cfg):
    """Journal each prompt atomically. Stop after the first wave meeting all quotas."""
    policy = cfg["probe"]
    actor.options.update(probe_only=True, sampling_top_p=policy["top_p"])
    results = []
    review = []
    journal = run / "probes.jsonl"
    if journal.exists():
        with journal.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                if row["id"] != pool[len(results)]["id"]:
                    raise ValueError("Changed probe order")
                if row["bucket"] == "review":
                    review.append(row)
                results.append({k: v for k, v in row.items() if k != "draws"})
    info = select(pool, results, cfg)
    with journal.open("a", encoding="utf8") as out:
        for i in range(len(results), len(pool)):
            if info["ready"] and i % policy["wave"] == 0:
                break
            case = pool[i]
            cache = []

            def sample(j, case=case, cache=cache):
                def seed(k):
                    return int(fingerprint([cfg["seed"], "probe", case["id"], k])[:12], 16)

                if j == len(cache):
                    count = (
                        policy["first"]
                        if j == 0
                        else min(policy["first"], policy["retry_rare"], policy["retry_zero"])
                    )
                    cache.extend(
                        map(
                            response,
                            actor.siblings(case, [seed(k) for k in range(j, j + max(count, 1))]),
                        )
                    )
                return cache[j]

            trial = probe(case, sample, cfg)
            if trial["bucket"] == "review":
                review.append(trial)
            out.write(json.dumps(trial, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            results.append({k: v for k, v in trial.items() if k != "draws"})
            if (i + 1) % policy["wave"] == 0 or i + 1 == len(pool):
                info = select(pool, results, cfg)
                write(run / "selection.json", info)
            write(
                run / "status.json",
                {"stage": "sampling", "seen": i + 1, "total": len(pool), "review": len(review)},
            )
    actor.options.update(probe_only=False, sampling_top_p=1.0)
    info = select(pool, results, cfg)
    write(run / "selection.json", info)
    write(
        run / "review-queue.json",
        [
            {
                "id": r["id"],
                "attempts": r["attempts"],
                "example": max(r["draws"], key=lambda x: x["reward"]),
            }
            for r in review
        ],
    )
    if not info["ready"]:
        raise ValueError("Insufficient training-only cases. No GRPO update. " + str(info["shortage"]))
    return info["selected"]


def execute(run, job):
    import torch
    from unsloth import FastModel

    from training.sft import initialize, restore_alpha

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    cfg = job["config"]
    validate_schedule(cfg)
    model, tok, _ = initialize(read(run / "sft" / "training.json"), cfg["sft"]["max_length"])

    def restore(path):
        digest = checksum(path / "adapter_model.safetensors")
        report = read(path / ("receipt.json" if path.name == "grpo" else "fit-report.json"))
        if digest != report["weights"]:
            raise ValueError("Adapter mismatch")
        FastModel.for_training(model)
        restore_alpha(
            model,
            {
                "parent_adapter": str(path),
                "parent_sha256": digest,
                "parent_config_sha256": checksum(path / "adapter_config.json"),
            },
        )
        FastModel.for_inference(model)
        model.eval()
        return digest

    opts = {
        "context_tokens": cfg["sft"]["max_length"],
        "plan_tokens": cfg["probe"]["max_new_tokens"],
        "temperature": cfg["probe"]["temperature"],
        "clip": cfg["grpo"]["clip"],
        "kl_beta": cfg["grpo"].get("kl_beta", 0.02),
        "anchor_weight": cfg["grpo"]["anchor_weight"],
        "max_grad_norm": cfg.get("schedule", {}).get("max_grad_norm", 1.0),
        "max_clipped_fraction": cfg.get("schedule", {}).get("max_clipped_fraction", 0.5),
    }

    actor = TrajectoryActor(model, tok, opts)
    experiment(run, job, actor, restore)


def experiment(run, job, actor, restore):
    cfg = job["config"]
    root = Path(job["data"])
    parent = restore(run / "sft" / "adapter")
    source = run / "probe-parent.json"
    tag = {"weights": parent, "job": fingerprint(job)}
    if source.exists() and read(source) != tag:
        raise ValueError("Stale probe cache")
    write(source, tag)
    parts = {k: read_cases(root / (k + ".json.gz")) for k in ("validation", "unseen")}
    before = {k: evaluate(actor, data, run, "sft-" + k, cfg, parent) for k, data in parts.items()}
    pool = read_cases(root / "pool.json.gz")
    chosen = mine(actor, pool, run, cfg)
    if "schedule" in cfg:

        def fit(shard, out, digest):
            update(actor, shard, pool, out, cfg, digest)

        def score(rows, out, tag, digest):
            return evaluate(actor, rows, out, tag, cfg, digest)

        best = run_cycles(run, cfg, chosen, parts["validation"], parent, restore, fit, score)
    else:
        if not (run / "grpo").exists():
            update(actor, chosen, pool, run, cfg, parent)
        verify_adapter(run / "grpo", parent)
        best = None
    digest = restore(run / "grpo")
    comparisons = {
        k: compare(data, before[k], evaluate(actor, data, run, "grpo-" + k, cfg, digest))
        for k, data in parts.items()
    }
    winner = gate(comparisons)
    if best and not best["accepted"]:
        winner["selected"] = "sft"
        winner["blocked_by"].append("No cycle passed promotion")
    if best:
        winner["comparison_cycle"] = best["cycle"]
    use_grpo = winner["selected"] == "grpo"
    winner["adapter"] = "grpo" if use_grpo else "sft/adapter"
    winner["weights"] = digest if use_grpo else parent
    write(run / "validation.json", {"comparisons": comparisons, "decision": winner})
    # Selection is fixed before this file is read. No locked errors are mined.
    locked = read_cases(Path(job["locked"]))
    candidate = evaluate(actor, locked, run, "grpo-locked", cfg, digest)
    restore(run / "sft" / "adapter")
    sft = evaluate(actor, locked, run, "sft-locked", cfg, parent)
    with actor.model.disable_adapter():
        base = evaluate(actor, locked, run, "base-locked", cfg, job["base_model"])
    write(
        run / "locked.json",
        {"base_to_sft": compare(locked, base, sft), "sft_to_grpo": compare(locked, sft, candidate)},
    )
    from evaluation.report import publish

    publish(run, locked, base, sft, candidate, winner)
    write(run / "status.json", {"stage": "complete", "decision": winner, "deployed": False})
