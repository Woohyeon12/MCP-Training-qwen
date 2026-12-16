"""Training-only failure mining, live policy sampling, validation and a separate locked test."""

import json
import random
import tempfile
import time
from pathlib import Path

from generation.dataset import cases as read_cases
from settings import checksum, fingerprint, read, write
from training.grpo import assign_credit, optimize
from training.scoring import compare, gate, grade, probe, select


def response(draw):
    return [e["raw"] for e in draw["events"]], all(e["finished"] for e in draw["events"])


def score_draw(draw, case, cfg):
    raw, end = response(draw)
    score = grade(case, raw, end, cfg["reward"])
    draw["result"].update(score)
    if "turn_rewards" in score:
        for event, value in zip(draw["events"], score["turn_rewards"], strict=True):
            event["reward"] = value
    return draw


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


def evaluate(actor, cases, run, tag, cfg, digest):
    """One greedy attempt per question. A cached prefix belongs to one model only."""
    path = run / "scores" / (tag + ".json")
    saved = read(path) if path.exists() else {"model": digest, "rows": []}
    rows = saved["rows"]
    if saved["model"] != digest or [r["id"] for r in rows] != [c["id"] for c in cases[: len(rows)]]:
        raise ValueError("Stale evaluation " + tag)
    for i, case in enumerate(cases[len(rows) :], len(rows) + 1):
        start = time.perf_counter()
        raw, end = response(actor.run(case, None))
        latency = round(time.perf_counter() - start, 4)
        rows.append(
            dict(
                id=case["id"],
                raw=raw,
                finished=end,
                seconds=latency,
                **grade(case, raw, end, cfg["reward"]),
            )
        )
        if i % 10 == 0 or i == len(cases):
            write(path, saved)
            write(run / "status.json", {"stage": tag, "seen": i, "total": len(cases)})
    return rows


def retain_turns(tok, rows, cfg):
    from training.dataset import anchors

    return [turn for row in rows for turn in anchors(tok, row, cfg)]


def update(actor, selected, pool, run, cfg, parent):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from unsloth import FastModel

    model = actor.model

    def snapshot():
        return {
            k: v.detach().to("cpu", copy=True)
            for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()
        }

    anchor = snapshot()
    opts = cfg["grpo"]
    FastModel.for_training(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=opts["learning_rate"], weight_decay=0.0, foreach=False)
    cases = {x["id"]: x for x in pool}
    difficult = [uid for k, ids in selected.items() if k != "retain" for uid in ids]
    keep = selected["retain"]
    if len(set(difficult + keep)) != sum(cfg["cohort"].values()):
        raise ValueError("Not a full disjoint cohort")
    if not difficult:
        raise ValueError("No SFT failures")
    rng = random.Random(cfg["seed"])
    batches = []
    step = opts["gradient_accumulation"]
    for _ in range(opts["epochs"]):
        rng.shuffle(difficult)
        rng.shuffle(keep)
        for i in range(0, len(difficult), step):
            lo = i * len(keep) // len(difficult)
            hi = min(len(keep), (i + step) * len(keep) // len(difficult))
            batches.append((difficult[i : i + step], keep[lo:hi]))
    stamp = fingerprint([parent, cfg, batches])
    state = run / "grpo-resume.pt"
    log = []
    if state.is_file():
        checkpoint = torch.load(state, map_location="cpu", weights_only=True)
        if checkpoint["stamp"] != stamp:
            raise ValueError("Stale checkpoint")
        set_peft_model_state_dict(model, checkpoint["adapter"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        log = checkpoint["log"]
        del checkpoint
    deferred = []
    for index, (ids, anchors) in enumerate(batches):
        if index < len(log):
            deferred = [] if log[index]["update"] else deferred + anchors
            continue
        deferred.extend(anchors)
        FastModel.for_inference(model)
        model.eval()
        groups = []
        observed = {}
        for uid in ids:
            seeds = [
                int(fingerprint([cfg["seed"], uid, index, j])[:12], 16)
                for j in range(opts["group_size"])
            ]
            siblings = [score_draw(draw, cases[uid], cfg) for draw in actor.siblings(cases[uid], seeds)]
            success = sum(x["result"]["passed"] for x in siblings)
            usable = bool(success and all(x["turns"] for x in siblings) and assign_credit(siblings))
            if usable:
                groups.append(siblings)
            observed[uid] = {
                "passes": success,
                "used": usable,
                "rewards": [x["result"]["reward"] for x in siblings],
            }
        stats = None
        if groups:
            FastModel.for_training(model)
            model.train()
            retained = retain_turns(actor.tok, [cases[uid] for uid in deferred], cfg)
            stats = optimize(actor, groups, optimizer, params, anchor, retained)
            stats.update(anchors=len(deferred), anchor_turns=len(retained))
            deferred = []
        log.append({"batch": index, "observed": observed, "update": stats})
        write(
            run / "status.json",
            {"stage": "grpo", "batch": index + 1, "total": len(batches), "active": len(groups)},
        )
        if (index + 1) % 8 == 0 or index == len(batches) - 1:
            partial = state.with_suffix(".partial")
            torch.save(
                {"stamp": stamp, "adapter": snapshot(), "optimizer": optimizer.state_dict(), "log": log},
                partial,
            )
            partial.replace(state)
            write(run / "updates.json", log)
    if not any(v["update"] and v["update"]["gradient"] > 0 for v in log):
        raise ValueError("No informative GRPO gradients. Keep SFT.")
    target = run / "grpo"
    if deferred:
        # Do not silently drop anchors in a final tied group.
        from training.grpo import token_logps

        FastModel.for_training(model)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tail = retain_turns(actor.tok, [cases[uid] for uid in deferred], cfg)
        for turn in tail:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce = -token_logps(model, turn, 1.0).mean()
            (ce * opts["anchor_weight"] / len(tail)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
    with tempfile.TemporaryDirectory(dir=run) as folder:
        path = Path(folder) / "adapter"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        actor.tok.save_pretrained(path)
        write(
            path / "receipt.json",
            {
                "parent": parent,
                "stamp": stamp,
                "tail_anchors": deferred,
                "weights": checksum(path / "adapter_model.safetensors"),
            },
        )
        path.rename(target)
    state.unlink(missing_ok=True)


def execute(run, job):
    import torch
    from unsloth import FastModel

    from training.sft import initialize, restore_alpha

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    cfg = job["config"]
    root = Path(job["data"])
    model, tok, _ = initialize(read(run / "sft" / "training.json"), cfg["sft"]["max_length"])

    def restore(path):
        digest = checksum(path / "adapter_model.safetensors")
        report = read(path / ("receipt.json" if path.name == "grpo" else "fit-report.json"))
        if digest != report["weights"]:
            raise ValueError("Adapter mismatch")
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
    }
    from training.rollouts import TrajectoryActor

    actor = TrajectoryActor(model, tok, opts)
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
    if not (run / "grpo").exists():
        update(actor, chosen, pool, run, cfg, parent)
    if read(run / "grpo" / "receipt.json")["parent"] != parent:
        raise ValueError("Wrong parent")
    digest = restore(run / "grpo")
    comparisons = {
        k: compare(data, before[k], evaluate(actor, data, run, "grpo-" + k, cfg, digest))
        for k, data in parts.items()
    }
    winner = gate(comparisons)
    write(run / "validation.json", {"comparisons": comparisons, "decision": winner})
    # Selection is fixed before this file is read. No locked errors are mined.
    locked = read_cases(Path(job["locked"]))
    candidate = evaluate(actor, locked, run, "grpo-locked", cfg, digest)
    restore(run / "sft" / "adapter")
    sft = evaluate(actor, locked, run, "sft-locked", cfg, parent)
    with model.disable_adapter():
        base = evaluate(actor, locked, run, "base-locked", cfg, job["base_model"])
    write(
        run / "locked.json",
        {"base_to_sft": compare(locked, base, sft), "sft_to_grpo": compare(locked, sft, candidate)},
    )
    from training.report import publish

    publish(run, locked, base, sft, candidate, winner)
    write(run / "status.json", {"stage": "complete", "decision": winner, "deployed": False})
