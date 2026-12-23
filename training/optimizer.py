"""Apply one resumable GRPO cohort update against a fixed parent adapter."""

import random
import tempfile
from pathlib import Path

from settings import checksum, fingerprint, write
from training.grpo import optimize, sample_group
from training.rollouts import score_draw


def retain_turns(tok, rows, cfg):
    from training.dataset import anchors

    return [turn for row in rows for turn in anchors(tok, row, cfg)]


def rollout_group(actor, case, index, cfg):
    def draw(offset, count):
        seeds = [
            int(fingerprint([cfg["seed"], case["id"], index, j])[:12], 16)
            for j in range(offset, offset + count)
        ]
        return [score_draw(item, case, cfg) for item in actor.siblings(case, seeds)]

    siblings, active = sample_group(draw, cfg["grpo"]["group_size"], cfg.get("schedule", {}))
    return active, {
        "passes": sum(item["result"]["passed"] for item in siblings),
        "used": bool(active),
        "rewards": [item["result"]["reward"] for item in siblings],
    }


def make_batches(selected, cases, cfg):
    """Keep the original seed and order for compatibility with saved optimizer stamps."""
    opts = cfg["grpo"]
    difficult = [uid for k, ids in selected.items() if k != "retain" for uid in ids]
    keep = list(selected["retain"])
    ids = difficult + keep
    if (
        len(set(ids)) != len(ids)
        or not set(ids) <= cases.keys()
        or any(not uid.startswith("pool-mcp-") for uid in ids)
    ):
        raise ValueError("Invalid or duplicated training cohort")
    if "schedule" not in cfg and len(ids) != sum(cfg["cohort"].values()):
        raise ValueError("Incomplete training cohort")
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
    return batches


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
    batches = make_batches(selected, cases, cfg)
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
    interval = cfg.get("schedule", {}).get("checkpoint_every", 8)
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
            group, observed[uid] = rollout_group(actor, cases[uid], index, cfg)
            if group:
                groups.append(group)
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
        if (index + 1) % interval == 0 or index == len(batches) - 1:
            partial = state.with_suffix(".partial")
            torch.save(
                {"stamp": stamp, "adapter": snapshot(), "optimizer": optimizer.state_dict(), "log": log},
                partial,
            )
            partial.replace(state)
            write(run / "updates.json", log)
    write(run / "updates.json", log)
    if not any(v["update"] and v["update"]["gradient"] > 0 for v in log):
        if "schedule" not in cfg:
            raise ValueError("No informative GRPO gradients. Keep SFT.")
        state.unlink(missing_ok=True)
        return
    target = run / "grpo"
    if deferred and opts["anchor_weight"]:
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
        limit = actor.options.get("max_grad_norm", 1.0)
        torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)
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
                "config": checksum(path / "adapter_config.json"),
            },
        )
        path.rename(target)
    state.unlink(missing_ok=True)
