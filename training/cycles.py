"""Partition a mined cohort, compare each challenger on a fresh fold and resume safely."""

import math
import random
import shutil
import tempfile
from pathlib import Path
from statistics import fmean

from settings import checksum, fingerprint, read, write


def validate_schedule(cfg):
    if "schedule" not in cfg:
        return  # Frozen single-pass jobs use their original checkpoint format.
    policy = cfg["schedule"]
    for key in ("cycles", "checkpoint_every", "score_every", "min_correct_gain"):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError(f"schedule.{key} must be a positive integer")
    for key in (
        "min_reward_gain",
        "min_reward_spread",
        "turn_weight",
        "max_advantage",
        "max_grad_norm",
        "max_clipped_fraction",
    ):
        value = policy[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid schedule.{key}")
    if (
        policy["turn_weight"] > 1
        or policy["max_clipped_fraction"] > 1
        or not policy["max_advantage"]
        or not policy["max_grad_norm"]
    ):
        raise ValueError("Invalid GRPO credit or clipping limits")
    targets = policy["sample_targets"]
    if (
        not targets
        or any(type(v) is not int or v < 2 for v in targets)
        or sorted(set(targets)) != targets
    ):
        raise ValueError("schedule.sample_targets must be strictly increasing integers >= 2")
    for key in ("group_size", "gradient_accumulation", "epochs"):
        if type(cfg["grpo"][key]) is not int or cfg["grpo"][key] < 1:
            raise ValueError(f"Invalid grpo.{key}")
    if any(type(n) is not int or n < 0 for n in cfg["cohort"].values()):
        raise ValueError("Invalid selection quota")
    hard = sum(cfg["cohort"].values()) - cfg["cohort"]["retain"]
    required = policy["cycles"] * policy["min_correct_gain"]
    if hard < policy["cycles"] or cfg["sizes"]["validation"] < required:
        raise ValueError("Not enough hard cases or validation rows for this schedule")


def partitions(selected, validation, cfg):
    """Round-robin within each bucket. Every selected ID belongs to exactly one cycle."""
    n = cfg["schedule"]["cycles"]
    ids = [uid for group in selected.values() for uid in group]
    held = [row["id"] for row in validation]
    if (
        not all(uid.startswith("pool-mcp-") for uid in ids)
        or any(uid.startswith("pool-mcp-") for uid in held)
        or len(set(ids + held)) != len(ids) + len(held)
        or len(ids) != sum(cfg["cohort"].values())
        or len(selected["retain"]) != cfg["cohort"]["retain"]
        or len(held) != cfg["sizes"]["validation"]
    ):
        raise ValueError("Incomplete or overlapping training and validation splits")
    rng = random.Random(cfg["seed"])
    shards = [{name: [] for name in selected} for _ in range(n)]
    offset = 0
    for name in sorted(selected):
        values = list(selected[name])
        rng.shuffle(values)
        for i, uid in enumerate(values):
            shards[(offset + i) % n][name].append(uid)
        if name != "retain":
            offset += len(values)
    folds = list(validation)
    rng.shuffle(folds)
    return [(shard, folds[i::n]) for i, shard in enumerate(shards)]


def performance(rows):
    return {
        "total": len(rows),
        "correct": sum(row["passed"] for row in rows),
        "reward": fmean(row["reward"] for row in rows),
    }


def promoted(before, after, policy):
    return (
        before["total"] == after["total"] > 0
        and after["correct"] - before["correct"] >= policy["min_correct_gain"]
        and after["reward"] - before["reward"] >= policy["min_reward_gain"]
    )


def verify_adapter(folder, parent=None):
    receipt = read(folder / "receipt.json")
    digest = checksum(folder / "adapter_model.safetensors")
    if not receipt.get("parent") or receipt["parent"] == digest or digest != receipt["weights"]:
        raise ValueError("GRPO adapter or parent mismatch")
    if parent is not None and receipt["parent"] != parent:
        raise ValueError("GRPO parent changed")
    if "config" in receipt and receipt["config"] != checksum(folder / "adapter_config.json"):
        raise ValueError("GRPO adapter configuration changed")
    return digest


def challenger(history):
    """Use the last promotion or, only for reporting, the strongest alternative."""
    contenders = [entry for entry in history if entry["updates"]]
    if not contenders:
        raise ValueError("No informative GRPO gradients. Keep SFT.")
    for entry in reversed(contenders):
        if entry["accepted"]:
            return entry

    def gain(row):
        a, b = row["before"], row["after"]
        return (b["correct"] - a["correct"]) / a["total"], b["reward"] - a["reward"]

    return max(contenders, key=gain)


def run_cycles(run, cfg, selected, validation, initial, restore, fit, score):
    """Only accepted adapters become parents. Never inspect the locked panel here."""
    policy = cfg["schedule"]
    champion, digest = run / "sft" / "adapter", initial
    history, updates = [], []
    for index, (shard, fold) in enumerate(partitions(selected, validation, cfg), 1):
        out = run / f"cycle-{index:02}"
        out.mkdir(exist_ok=True)
        stamp = fingerprint([cfg, index, digest, shard, [row["id"] for row in fold]])
        job = {"stamp": stamp, "parent": digest, "cycle": index}
        contract = out / "job.json"
        if not contract.exists() and not any(out.iterdir()):
            write(contract, job)
        if not contract.exists() or read(contract) != job:
            raise ValueError("Changed cycle inputs")
        path = out / "decision.json"
        candidate = out / "grpo"
        if not path.exists():
            write(run / "status.json", {"stage": "cycle", "cycles": policy["cycles"], **job})
            if restore(champion) != digest:
                raise ValueError("Selected parent changed")
            before = performance(score(fold, out, "parent", digest))
            if not candidate.exists():
                fit(shard, out, digest)
            if candidate.exists():
                expected = verify_adapter(candidate, digest)
                if restore(candidate) != expected:
                    raise ValueError("Candidate restore mismatch")
                after = performance(score(fold, out, "candidate", expected))
            else:
                expected, after = None, before
            write(path, dict(job, weights=expected, before=before, after=after))

        decision = read(path)
        if any(decision[k] != v for k, v in job.items()):
            raise ValueError("Stale cycle decision")
        logs = read(out / "updates.json")
        updates.extend(logs)
        count = sum(bool(row["update"] and row["update"]["gradient"] > 0) for row in logs)
        if bool(count) != bool(decision["weights"]):
            raise ValueError("Cycle update and adapter disagree")
        if count and verify_adapter(candidate, digest) != decision["weights"]:
            raise ValueError("Cycle weights changed")
        before, after = decision["before"], decision["after"]
        if before["total"] != len(fold) or after["total"] != len(fold):
            raise ValueError("Incomplete cycle validation")
        accepted = bool(count and promoted(before, after, policy))
        if accepted:
            champion, digest = candidate, decision["weights"]
        history.append(dict(decision, updates=count, accepted=accepted))
        write(run / "cycles.json", history)
        write(run / "updates.json", updates)

    best = challenger(history)
    source = run / f"cycle-{best['cycle']:02}" / "grpo"
    target = run / "grpo"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=run) as directory:
            copy = Path(directory) / "grpo"
            shutil.copytree(source, copy)
            copy.rename(target)
    if verify_adapter(target, best["parent"]) != best["weights"]:
        raise ValueError("Stale GRPO challenger")
    return best
