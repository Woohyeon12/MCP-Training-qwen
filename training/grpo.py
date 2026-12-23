"""Policy loss, per-turn credit and retention of correct calls."""

from collections import defaultdict
from statistics import fmean, pstdev


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_logps(model, turn, temperature, device="cuda"):
    """Only sampled assistant tokens contribute. Include EOS. Never retokenize generated text."""
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    prompt, action = turn["prompt"], turn["action"]
    require(
        prompt and action and len(prompt) + len(action) <= model._policy_context_limit,
        "Truncated or empty decision",
    )
    tokens = torch.tensor([prompt + action], device=device, dtype=torch.long)
    core = model.get_base_model()
    states = core.model(
        input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False, return_dict=True
    ).last_hidden_state[0, len(prompt) - 1 : -1]
    head = core.get_output_embeddings()

    def selected(h, y):
        return -F.cross_entropy(head(h).float() / temperature, y, reduction="none")

    parts = []
    for h, y in zip(states.split(64), tokens[0, len(prompt) :].split(64), strict=True):
        parts.append(
            checkpoint(selected, h, y, use_reentrant=False)
            if torch.is_grad_enabled()
            else selected(h, y)
        )
    return torch.cat(parts)


def clipped_loss(current, old, reference, advantage, hp):
    """Use the actual rollout temperature and the cycle's fixed KL reference."""
    import torch

    require(
        current.shape == old.shape == reference.shape and current.ndim == 1 and current.numel(),
        "Log-probability length mismatch",
    )
    old, reference = old.detach(), reference.detach()
    ratio = (current - old).clamp(-20, 20).exp()
    bound = ratio.clamp(1 - hp["clip"], 1 + hp["clip"])
    delta = reference - current
    kl = delta.exp() - delta - 1
    objective = -torch.minimum(ratio * advantage, bound * advantage) + hp["kl_beta"] * kl
    return objective, kl.detach(), ((ratio.detach() - 1).abs() > hp["clip"])


def standardized(values):
    mean, sd = fmean(values), pstdev(values)
    return [(value - mean) / sd for value in values] if sd > 1e-6 else [0.0] * len(values)


def assign_credit(group, policy=None):
    """Compare model actions at matching observations. Failed traces never earn positive credit."""
    scores = [item["result"]["reward"] for item in group]
    policy = policy or {}
    if max(scores) - min(scores) < policy.get("min_reward_spread", 0.08):
        return False
    spans = defaultdict(list)
    for item in group:
        passed = item["result"]["passed"]
        for event, turn in zip(item["events"], item["turns"], strict=True):
            # Earlier correct calls must not take the blame for a bad continuation.
            if passed or event["reward"] < 0:
                spans[tuple(turn["prompt"])].append((item, event, turn))
    weight = policy.get("turn_weight", 0.3)
    bound = policy.get("max_advantage", 3.0)
    useful = False
    for decisions in spans.values():
        if len({item["result"]["passed"] for item, _, _ in decisions}) < 2:
            continue
        if len({tuple(turn["action"]) for _, _, turn in decisions}) < 2:
            continue
        whole = standardized([item["result"]["reward"] for item, _, _ in decisions])
        process = standardized([event["reward"] for _, event, _ in decisions])
        for (item, _, turn), a, b in zip(decisions, whole, process, strict=True):
            value = (1 - weight) * a + weight * b
            if item["result"]["passed"]:
                turn["advantage"] = max(0.0, min(bound, value))
                useful |= turn["advantage"] > 0
            else:
                turn["advantage"] = min(0.0, max(-bound, value))
    return useful


def sample_group(draw, batch, policy):
    """Grow a single question's on-policy sample only while a useful contrast is missing."""
    require(type(batch) is int and batch > 0, "Expected a positive rollout batch size")
    siblings = []
    for target in policy.get("sample_targets", [batch]):
        while len(siblings) < target:
            count = min(batch, target - len(siblings))
            chunk = draw(len(siblings), count)
            require(len(chunk) == count, "Incomplete rollout batch")
            siblings.extend(chunk)
        if all(item["result"]["passed"] for item in siblings):
            break
        if any(item["result"]["passed"] for item in siblings) and assign_credit(siblings, policy):
            active = [
                {"turns": [turn for turn in item["turns"] if turn.get("advantage")]} for item in siblings
            ]
            return siblings, [item for item in active if item["turns"]]
    return siblings, []


def optimize(actor, groups, optimizer, params, anchor, retained=()):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = actor.model
    temperature = actor.options["temperature"]
    ratio_options = {key: actor.options[key] for key in ("clip", "kl_beta")}
    optimizer.zero_grad(set_to_none=True)
    loss_value = kl_value = tokens = clipped_count = 0
    # Adaptive sampling must not upweight questions merely because they took more attempts.
    active = [(draw, len(group)) for group in groups for draw in group]
    # Compare with the cycle's accepted parent using the same allocated backbone.
    current_weights = {
        name: value.detach().to("cpu", copy=True)
        for name, value in get_peft_model_state_dict(model, save_embedding_layers=False).items()
    }
    if current_weights.keys() != anchor.keys():
        raise ValueError("Reference and active LoRA tensors differ")
    try:
        set_peft_model_state_dict(model, anchor)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for draw, _ in active:
                for turn in draw["turns"]:
                    turn["reference"] = token_logps(model, turn, temperature).cpu()
    finally:
        set_peft_model_state_dict(model, current_weights)
        model.train()
    del current_weights
    for draw, group_size in active:
        size = sum(len(turn["action"]) for turn in draw["turns"])
        for turn in draw["turns"]:
            ref = turn.pop("reference").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                current = token_logps(model, turn, temperature)
            old = torch.tensor(turn["behavior"], dtype=torch.float32, device="cuda")
            losses, kl, clipped = clipped_loss(current, old, ref, turn["advantage"], ratio_options)
            value = losses.sum() / (len(groups) * group_size * size)
            if not torch.isfinite(value):
                raise ValueError("Non-finite GRPO loss")
            value.backward()
            loss_value += float(value.detach())
            kl_value += float(kl.sum())
            tokens += current.numel()
            clipped_count += int(clipped.sum())
            del ref, current, losses, kl, clipped, old, value
    if not tokens or clipped_count / tokens > actor.options.get("max_clipped_fraction", 0.5):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("Sample and training policy probabilities disagree")
    retention_loss = 0.0
    for turn in retained:
        # Replay previously correct assistant tokens using ordinary CE, with no prompt loss.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = (
                -token_logps(model, turn, 1.0).mean() * actor.options["anchor_weight"] / len(retained)
            )
        if not torch.isfinite(value):
            raise ValueError("Non-finite retention loss")
        value.backward()
        retention_loss += float(value.detach())
    limit = actor.options.get("max_grad_norm", 1.0)
    grad = float(torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True))
    if grad:
        optimizer.step()
    return {
        "loss": loss_value,
        "kl": kl_value / tokens,
        "clip_fraction": clipped_count / tokens,
        "gradient": grad,
        "assistant_tokens": tokens,
        "retention_loss": retention_loss,
    }
