"""One generation batch of on-policy, multi-turn process-reward GRPO on a single QLoRA GPU."""
import argparse
import gzip
import json
import math
from contextlib import nullcontext
from pathlib import Path

from common import CFG, ROOT, RUN, FOLLOWUP_MODE, data_digest, digest, read, write, utc
from process_rewards import HP, VERSION, advantages, require


def token_logps(model, turn, temperature, device="cuda"):
    """Only sampled assistant tokens contribute. Include EOS. Never retokenize generated text."""
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    prompt, action = turn["prompt"], turn["action"]
    require(prompt and action and len(prompt)+len(action) <= HP["context"], "Truncated or empty decision")
    tokens = torch.tensor([prompt+action], device=device, dtype=torch.long)
    core = model.get_base_model()
    states = core.model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False,
                        return_dict=True).last_hidden_state[0, len(prompt)-1:-1]
    head = core.get_output_embeddings()
    def selected(h, y):
        return -F.cross_entropy(head(h).float()/temperature, y, reduction="none")
    parts = []
    for h, y in zip(states.split(64), tokens[0, len(prompt):].split(64), strict=True):
        parts.append(checkpoint(selected, h, y, use_reentrant=False) if torch.is_grad_enabled() else selected(h, y))
    return torch.cat(parts)


def clipped_loss(current, old, reference, advantage, hp=HP):
    """Old log p came from vLLM after temperature. The KL anchor is the immutable SFT alpha."""
    import torch
    require(current.shape == old.shape == reference.shape and current.ndim == 1 and current.numel(),
            "Log-probability length mismatch")
    old, reference = old.detach(), reference.detach()
    ratio = (current-old).clamp(-20, 20).exp()
    bound = ratio.clamp(1-hp["clip"], 1+hp["clip"])
    delta = reference-current
    kl = delta.exp()-delta-1
    objective = -torch.minimum(ratio*advantage, bound*advantage) + hp["kl_beta"]*kl
    return objective, kl.detach(), ((ratio.detach()-1).abs() > hp["clip"])


def active_groups(groups, hp=HP):
    """Ignore ties only when every turn's relative credit vanishes."""
    useful = []
    for group in groups:
        require(len(group) == hp["group_size"] and len({r["seed"] for r in group}) == len(group)
                and len({r["id"] for r in group}) == 1 and len({data_digest(r["turns"][0]["prompt"]) for r in group}) == 1,
                "Invalid siblings or initial prompts")
        credit = advantages([r["score"] for r in group], hp)
        for r, weights in zip(group, credit, strict=True):
            require(len(r["turns"]) == len(weights) <= hp["max_turns"], "Turn alignment")
            for t, w in zip(r["turns"], weights, strict=True):
                require(0 < len(t["action"]) == len(t["behavior"]) <= hp["max_new"]
                        and len(t["prompt"]) + len(t["action"]) <= hp["context"]
                        and all(math.isfinite(x) and x <= 1e-4 for x in t["behavior"]), "Bad sampled probabilities")
                t["advantage"] = w
        if any(abs(w) > 1e-8 for weights in credit for w in weights):
            useful.append(group)
    return useful


def load_batch(trial, contract):
    path = trial/"rollouts.json.gz"
    require(digest(path) == contract["rollout_sha256"], "Sampling record changed")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        groups = json.load(f)
    require(len(groups) == HP["questions_per_batch"] == len(set(contract["ids"]))
            and [g[0]["id"] for g in groups] == contract["ids"]
            and all(r["policy_sha256"] == contract["policy"]["parent_sha256"] for g in groups for r in g),
            "Mixed policy or split")
    return active_groups(groups)


def build_model():
    """Same Qwen NF4 and LoRA topology as the signed SFT training driver."""
    from unsloth import FastModel
    import torch
    from bitsandbytes.nn import Params4bit
    from transformers import set_seed
    set_seed(HP["seed"])
    model, processor = FastModel.from_pretrained(model_name=CFG["base_model"], max_seq_length=HP["context"],
        dtype=torch.bfloat16, load_in_4bit=True, load_in_16bit=False, full_finetuning=False, device_map={"":0},
        use_gradient_checkpointing="unsloth", local_files_only=True)
    experts = [p for n,p in model.named_parameters() if ".experts." in n and p.ndim >= 2]
    require(experts and all(isinstance(p, Params4bit) and p.quant_state is not None
                            and p.quant_state.quant_type == "nf4" for p in experts), "Expected NF4 MoE experts")
    model = FastModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0., bias="none",
        finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, use_gradient_checkpointing="unsloth", random_state=HP["seed"])
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    return model, getattr(processor, "tokenizer", processor)


def update(model, batch, optimizer, params, hp=HP, device="cuda", report=None):
    """One step for at most five question groups. Each trajectory contributes the mean over its own tokens."""
    import torch
    optimizer.zero_grad(set_to_none=True)
    total_loss = total_kl = 0.
    tokens = clipped = turns = 0
    for group in batch:
        for path in group:
            count = sum(len(t["action"]) for t in path["turns"])
            for t in path["turns"]:
                # End the autocast context before each backward. Reusing cached casts across
                # turns can otherwise link a new decision to an already-freed LoRA graph.
                casting = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
                with casting:
                    current = token_logps(model, t, hp["temperature"], device)
                old = torch.tensor(t["behavior"], dtype=torch.float32, device=device)
                ref = t["reference"].to(device)
                losses, kl, outside = clipped_loss(current, old, ref, t["advantage"], hp)
                loss = losses.sum() / (len(batch)*len(group)*count)
                require(torch.isfinite(loss).item(), "Non-finite GRPO objective")
                loss.backward()
                tokens += current.numel()
                clipped += int(outside.sum())
                total_kl += float(kl.sum())
                total_loss += float(loss.detach())
                turns += 1
                if report and turns % 10 == 0:
                    report(turns, tokens)
                del loss, losses, current, old, ref, kl, outside
    require(tokens > 0 and clipped/tokens <= hp["max_clip_fraction"], "Sampling / training policies diverged")
    grad = float(torch.nn.utils.clip_grad_norm_(params, hp["grad_clip"], error_if_nonfinite=True))
    require(math.isfinite(grad) and grad > 0., "No usable policy gradient")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=total_loss, kl=total_kl/tokens, clip_fraction=clipped/tokens,
                grad_norm=grad, turns=turns, sampled_tokens=tokens, groups=len(batch))


def train(index):
    from machine import verify_docker_gpu
    verify_docker_gpu()
    require(FOLLOWUP_MODE == "process_grpo" and 1 <= index <= HP["questions"]//HP["questions_per_batch"],
            "Invalid GRPO batch")
    trial = RUN/f"round-{index:02d}/trials/01"
    out = trial/"fit"
    contract = read(trial/"contract.json")
    require(contract["protocol"] == VERSION and contract["hp"] == HP and contract["index"] == index
            and contract["fit_sha256"] == digest(Path(__file__)) and contract["experiment"] == digest(RUN/"experiment.json"),
            "Unbound GRPO configuration")
    groups = load_batch(trial, contract)
    require(groups, "No relative reward signal")
    def status(stage, **kw):
        write(out/"status.json", dict(stage=stage, index=index, updated=utc(), **kw))
    status("loading_nf4", active_groups=len(groups))
    model, tokenizer = build_model()
    import torch
    from feedback_trainer import restore_alpha
    from retention import seal_adapter
    require(torch.cuda.device_count() == 1, "Expected exactly one GPU")
    # Reference and actor take turns in one allocated backbone. Only sampled log p survives the swap.
    reference = restore_alpha(model, contract["reference"])
    model.eval()
    all_turns = [t for group in groups for r in group for t in r["turns"]]
    ordered = sorted(all_turns, key=lambda t: len(t["action"])+len(t["prompt"]), reverse=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i,t in enumerate(ordered):
            if i % 10 == 0:
                status("reference_logps", done=i, turns=len(ordered))
            t["reference"] = token_logps(model, t, HP["temperature"]).detach().cpu()
            require(torch.isfinite(t["reference"]).all().item(), "Non-finite frozen reference")
    model.train()
    policy = restore_alpha(model, contract["policy"])
    require(reference["tensors_verified"] == policy["tensors_verified"] > 0, "Incomplete LoRA reload")
    write(out/"parent-restore.json", {"reference":reference, "policy":policy})
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params = [p for _,p in named]
    topology = data_digest([(n,list(p.shape)) for n,p in named])
    require(all(p.dtype == torch.float32 for p in params), "Expected FP32 master adapters")
    optimizer = torch.optim.AdamW(params, lr=HP["learning_rate"], weight_decay=0., foreach=False)
    initial = contract["prior_steps"]
    if initial:
        last = Path(contract["policy"]["parent_adapter"]).parent/"optimizer.pt"
        require(digest(last) == contract["optimizer_sha256"], "Changed optimizer checkpoint")
        saved = torch.load(last, map_location="cpu", weights_only=True)
        require(saved["step"] == initial and saved["parent"] == policy["sha256"]
                and saved["topology"] == topology, "Stale optimizer or reordered LoRA tensors")
        optimizer.load_state_dict(saved["optimizer"])
        del saved
    steps = []
    for j in range(0, len(groups), 5):
        batch = groups[j:j+5]
        def report(turns, tokens):
            status("policy_gradient", step=initial+len(steps), groups_used=j, active_groups=len(groups),
                   turns=turns, sampled_tokens=tokens, peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        report(0,0)
        metrics = update(model, batch, optimizer, params, report=report)
        steps.append(metrics)
        write(out/"updates.json", steps)
    status("saving", step=initial+len(steps))
    require(all(torch.isfinite(p).all().item() for p in params), "Nonfinite adapter")
    dest = out/"final_adapter"
    model.save_pretrained(str(dest), safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(str(dest))
    manifest = seal_adapter(dest)
    sha = manifest["adapter_model.safetensors"]["sha256"]
    require(sha != policy["sha256"], "No adapter change")
    write(out/"adapter-manifest.json", manifest)
    tmp = out/".optimizer.tmp"
    torch.save({"step":initial+len(steps), "parent":sha, "topology":topology, "optimizer":optimizer.state_dict()}, tmp)
    tmp.replace(out/"optimizer.pt")
    status("completed", step=initial+len(steps), adapter=str(dest), sha256=sha, active_groups=len(groups),
           optimizer_sha256=digest(out/"optimizer.pt"), reference=reference["sha256"], parent=policy["sha256"],
           longest=max(len(t["prompt"])+len(t["action"]) for t in ordered),
           peak_mib=round(torch.cuda.max_memory_allocated()/2**20), metrics=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, type=int)
    train(parser.parse_args().batch)
