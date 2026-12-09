"""Completion-only causal LM examples. No model training is performed here."""
import json
def encode_action(row, tokenizer, max_length=None):
    """Use the same row['prompt'] serialization at inference. Fail rather than truncate dependencies."""
    prompt_ids=tokenizer.encode(row["prompt"],add_special_tokens=False)
    target_ids=tokenizer.encode(row["completion"],add_special_tokens=False)
    if tokenizer.eos_token_id is not None:target_ids=target_ids+[tokenizer.eos_token_id]
    if not target_ids:raise ValueError("empty completion")
    ids=prompt_ids+target_ids
    if max_length is not None and len(ids)>max_length:
        raise ValueError(f"{row['episode_id']} step {row['step_index']}: {len(ids)} tokens exceeds {max_length}; do not silently truncate observed dependencies")
    labels=[-100]*len(prompt_ids)+target_ids
    assert all(x==-100 for x in labels[:len(prompt_ids)])
    assert labels[len(prompt_ids):]==ids[len(prompt_ids):]
    return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":labels}
class CompletionOnlyCollator:
    def __init__(self,tokenizer):
        self.pad_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.pad_id is None:raise ValueError("tokenizer needs pad_token_id or eos_token_id")
    def __call__(self,features):
        import torch
        n=max(len(x["input_ids"]) for x in features)
        return {
          "input_ids":torch.tensor([x["input_ids"]+[self.pad_id]*(n-len(x["input_ids"])) for x in features]),
          "attention_mask":torch.tensor([x["attention_mask"]+[0]*(n-len(x["input_ids"])) for x in features]),
          "labels":torch.tensor([x["labels"]+[-100]*(n-len(x["input_ids"])) for x in features]),
        }
