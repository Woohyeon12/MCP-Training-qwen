"""Policy loss, per-turn credit and retention of correct calls."""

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
    """Use the sampled policy probabilities at the rollout temperature. The KL anchor is the immutable SFT alpha."""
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
    sd = pstdev(values)
    return [(value - fmean(values)) / sd for value in values] if sd > 1e-6 else [0.0] * len(values)


def assign_credit(group):
    scores = [item["result"]["reward"] for item in group]
    if max(scores) - min(scores) < 0.08 or not any(item["result"]["coverage"] > 0 for item in group):
        return False
    whole = standardized(scores)
    for index in range(max(len(item["turns"]) for item in group)):
        process = standardized(
            [sum(event["reward"] for event in item["events"][index:]) for item in group]
        )
        for item, a, b in zip(group, whole, process, strict=True):
            if index < len(item["turns"]):
                item["turns"][index]["advantage"] = 0.7 * a + 0.3 * b
    return True


def optimize(actor, groups, optimizer, params, anchor, retained=()):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = actor.model
    temperature = actor.options["temperature"]
    ratio_options = {key: actor.options[key] for key in ("clip", "kl_beta")}
    optimizer.zero_grad(set_to_none=True)
    loss_value = kl_value = tokens = clipped_count = 0
    active = [draw for group in groups for draw in group if draw["turns"]]
    # Compute KL probabilities from the unchanged alpha on the same allocated backbone.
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
            for draw in active:
                for turn in draw["turns"]:
                    turn["reference"] = token_logps(model, turn, temperature).cpu()
    finally:
        set_peft_model_state_dict(model, current_weights)
        model.train()
    del current_weights
    for draw in active:
        size = sum(len(turn["action"]) for turn in draw["turns"])
        for turn in draw["turns"]:
            ref = turn.pop("reference").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                current = token_logps(model, turn, temperature)
            old = torch.tensor(turn["behavior"], dtype=torch.float32, device="cuda")
            losses, kl, clipped = clipped_loss(current, old, ref, turn["advantage"], ratio_options)
            value = losses.sum() / (len(active) * size)
            if not torch.isfinite(value):
                raise ValueError("Non-finite GRPO loss")
            value.backward()
            loss_value += float(value.detach())
            kl_value += float(kl.sum())
            tokens += current.numel()
            clipped_count += int(clipped.sum())
            del ref, current, losses, kl, clipped, old, value
    if not tokens or clipped_count / tokens > 0.5:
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
    grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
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
