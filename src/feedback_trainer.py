"""Continue the pinned QLoRA adapter with normalized, decision-token weighted causal loss."""
from pathlib import Path

from common import digest


def restore_alpha(model, contract):
    import torch
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.tuners.tuners_utils import check_target_module_exists
    from safetensors.torch import load_file

    folder = Path(contract["parent_adapter"])
    path = folder / "adapter_model.safetensors"
    if digest(path) != contract["parent_sha256"] or digest(folder / "adapter_config.json") != contract["parent_config_sha256"]:
        raise ValueError("Parent adapter changed before initialization")
    current = model.peft_config["default"]
    previous = LoraConfig.from_pretrained(str(folder), local_files_only=True)
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_dora", "use_rslora",
                "target_parameters", "rank_pattern", "alpha_pattern", "fan_in_fan_out", "lora_bias"):
        if getattr(current, key, None) != getattr(previous, key, None):
            raise ValueError("Incompatible alpha adapter configuration: " + key)
    # Unsloth can save a more specific regex for the very same modules. Resolve both selectors
    # on the whole live backbone so an extra or missing layer is caught before any weights move.
    modules = [name for name, _ in model.get_base_model().named_modules() if name]
    def targets(config):
        return {name for name in modules if check_target_module_exists(config, name)}
    initialized, persisted = targets(current), targets(previous)
    if initialized != persisted or (not initialized and not previous.target_parameters):
        raise ValueError(f"Incompatible alpha target modules: added={sorted(initialized - persisted)[:5]}, "
                         f"missing={sorted(persisted - initialized)[:5]}")
    expected = load_file(str(path), device="cpu")
    result = set_peft_model_state_dict(model, expected, adapter_name="default")
    actual = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    if result.unexpected_keys or actual.keys() != expected.keys():
        raise ValueError("Incomplete parent adapter restore")
    trainable = {p.data_ptr() for p in model.parameters() if p.requires_grad}
    if trainable != {v.data_ptr() for v in actual.values()}:
        raise ValueError("Trainable tensors differ from parent adapter tensors")
    for name, value in actual.items():
        copy = value.detach().cpu()
        if copy.shape != expected[name].shape or not torch.equal(copy, expected[name].to(copy.dtype)):
            raise ValueError("Loaded tensor is not the selected alpha: " + name)
    return {"sha256":contract["parent_sha256"], "tensors_verified":len(actual),
            "target_modules_verified":len(initialized), "optimizer":"new"}


def action_mask(index):
    mask = [0] * index["length"]
    for start, end in index["feedback_spans"]:
        if not (0 < start < end <= len(mask)) or not any(a <= start < end <= b for a,b in index["label_spans"]):
            raise ValueError("Feedback token is outside a supervised answer")
        mask[start:end] = [1] * (end-start)
    if not any(mask):
        raise ValueError("Missing decision tokens")
    return mask


def token_weight_sum(batch):
    labels = batch["labels"][..., 1:]
    extra = batch["feedback_mask"][..., 1:]
    return ((labels != -100) * (1 + extra)).sum()


def causal_loss(hidden, head, labels, extra, denominator, chunk=64):
    """Project only supervised positions; checkpoint each block instead of storing full-vocabulary logits."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if hidden.shape[:2] != labels.shape or extra.shape != labels.shape or labels.shape[0] != 1:
        raise ValueError("Unsupported feedback batch")
    if ((extra != 0) & (labels == -100)).any() or (extra[...,0] != 0).any():
        raise ValueError("An unsupervised token has extra weight")
    selected = (labels[0,1:] != -100).nonzero().flatten() + 1
    def block(states, targets, weights):
        return (F.cross_entropy(head(states).float(), targets, reduction="none") * weights).sum()
    sums = []
    for positions in selected.split(chunk):
        if positions.numel():
            args = (hidden[0,positions-1], labels[0,positions], 1 + extra[0,positions])
            sums.append(checkpoint(block, *args, use_reentrant=False) if torch.is_grad_enabled() else block(*args))
    if not sums or int(denominator) < len(selected):
        raise ValueError("Invalid effective-batch denominator")
    return torch.stack(sums).sum() / denominator


def trainer_class(base):
    class FeedbackTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Our loss is already divided by the sum of weights of the whole accumulation window.
            self.model_accepts_loss_kwargs = True

        def get_batch_samples(self, epoch_iterator, num_batches, device):
            batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
            denominator = sum(token_weight_sum(batch) for batch in batches)
            return batches, denominator.to(device) if batches else None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if num_items_in_batch is None or self.args.world_size != 1:
                raise ValueError("Expected weighted normalization on assigned single GPU")
            net = self.accelerator.unwrap_model(model).get_base_model()
            outputs = net.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                use_cache=False, return_dict=True)
            loss = causal_loss(outputs.last_hidden_state, net.get_output_embeddings(), inputs["labels"],
                               inputs["feedback_mask"], num_items_in_batch)
            return (loss, outputs) if return_outputs else loss
    return FeedbackTrainer
