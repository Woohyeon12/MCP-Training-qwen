"""Train a fresh NF4 QLoRA with loss restricted to the audited assistant spans."""

import math
import tempfile
from pathlib import Path

from settings import checksum, read, write


def initialize(contract, max_length):
    """Use the same quantization and LoRA topology for SFT and its continuation."""
    import torch
    from bitsandbytes.nn import Params4bit
    from unsloth import FastModel

    options = contract["parameters"]
    model, processor = FastModel.from_pretrained(
        model_name=contract["base_model"],
        max_seq_length=max_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        load_in_16bit=False,
        full_finetuning=False,
        device_map={"": 0},
        use_gradient_checkpointing="unsloth",
        local_files_only=True,
    )
    experts = [
        (name, value)
        for name, value in model.named_parameters()
        if ".experts." in name and value.ndim >= 2
    ]
    if not experts or not all(
        isinstance(v, Params4bit) and v.quant_state is not None and v.quant_state.quant_type == "nf4"
        for _, v in experts
    ):
        raise RuntimeError("MoE 전문가가 4비트로 적재되지 않았습니다.")
    model = FastModel.get_peft_model(
        model,
        r=options["lora_rank"],
        lora_alpha=options["lora_alpha"],
        lora_dropout=0.0,
        bias="none",
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=options["seed"],
    )
    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".visual." in name for name, _ in trainable):
        raise RuntimeError("LoRA 학습 파라미터를 확인해 주세요.")
    model.config.use_cache = False
    if getattr(model.config, "text_config", None):
        model.config.text_config.use_cache = False
    tokenizer = getattr(processor, "tokenizer", processor)
    model._policy_context_limit = max_length
    return model, tokenizer, trainable


def train(args, contract):
    import numpy as np
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    run = args.run
    root = run / "sft-data"
    fit = run / "fit"
    status = run / "status.json"
    adapter = run / "adapter"
    options = contract["parameters"]
    if checksum(root / "READY.json") != contract["dataset_sha256"]:
        raise ValueError("학습 요청 이후 SFT 데이터셋이 바뀌었습니다.")
    ready = read(root / "READY.json")
    for split in ("train", "val"):
        for extension, key in (("i32", "tokens_sha256"), ("index.json", "index_sha256")):
            if checksum(root / f"{split}.{extension}") != ready["splits"][split][key]:
                raise ValueError(f"검수 원본과 토큰 파일이 일치하지 않습니다. {split}.{extension}")
    if adapter.is_dir():
        saved = read(adapter / "fit-report.json")
        if saved["weights"] != checksum(adapter / "adapter_model.safetensors") or saved[
            "contract"
        ] != checksum(run / "training.json"):
            raise ValueError("Saved SFT adapter mismatch")
        write(status, saved)
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("학습 컨테이너에는 지정 GPU 한 장이 필요합니다.")
    set_seed(options["seed"])

    class Data(torch.utils.data.Dataset):
        def __init__(self, split):
            self.rows = read(root / f"{split}.index.json")
            self.tokens = np.memmap(root / f"{split}.i32", dtype="<i4", mode="r")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            record = self.rows[index]
            offset, size = record["offset"], record["length"]
            ids = self.tokens[offset : offset + size].astype(np.int64).tolist()
            labels = [-100] * len(ids)
            for start, end in record["label_spans"]:
                labels[start:end] = ids[start:end]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    class Progress(TrainerCallback):
        def on_train_begin(self, trainer_args, state, control, **kwargs):
            write(
                status, {"stage": "training", "step": state.global_step, "total_steps": state.max_steps}
            )

        def on_log(self, trainer_args, state, control, logs=None, **kwargs):
            values = logs or {}
            for key in ("loss", "grad_norm"):
                if key in values and not math.isfinite(float(values[key])):
                    raise ValueError(f"유한하지 않은 학습 값 · {key}")
            write(
                status,
                {
                    "stage": "training",
                    "step": state.global_step,
                    "total_steps": state.max_steps,
                    **values,
                },
            )

    def collate(rows):
        if len(rows) != 1:
            raise ValueError("이 학습기는 토큰 길이가 다른 문항을 한 건씩 읽습니다.")
        return {key: torch.tensor([value], dtype=torch.long) for key, value in rows[0].items()}

    write(status, {"stage": "loading_model", "cases": ready["splits"]["train"]["n"]})
    model, tokenizer, trainable = initialize(contract, ready["max_length"])
    train_set, val_set = Data("train"), Data("val")
    steps = math.ceil(len(train_set) / options["gradient_accumulation"]) * options["epochs"]
    # Older SFT training.json files predate the configurable trainer schedule.
    warmup = max(options.get("min_warmup_steps", 5), round(steps * options.get("warmup_ratio", 0.05)))
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(fit),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=options["gradient_accumulation"],
            num_train_epochs=options["epochs"],
            learning_rate=options["learning_rate"],
            seed=options["seed"],
            bf16=True,
            optim="adamw_8bit",
            warmup_steps=min(steps, warmup),
            lr_scheduler_type=options.get("lr_scheduler_type", "cosine"),
            weight_decay=options.get("weight_decay", 0.01),
            max_grad_norm=options.get("max_grad_norm", 1.0),
            logging_steps=options.get("logging_steps", 5),
            logging_first_step=True,
            disable_tqdm=True,
            save_strategy="steps",
            save_steps=options.get("save_steps", 50),
            save_total_limit=options.get("save_total_limit", 1),
            eval_strategy="no",
            remove_unused_columns=False,
            report_to=[],
            gradient_checkpointing=True,
            logging_nan_inf_filter=False,
            prediction_loss_only=True,
        ),
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=collate,
        callbacks=[Progress()],
    )
    result = trainer.train(
        resume_from_checkpoint=get_last_checkpoint(str(fit)) if fit.is_dir() else None
    )
    if trainer.state.epoch < options["epochs"] - 0.001:
        raise RuntimeError("설정한 학습 에포크를 마치지 못했습니다.")
    metrics = trainer.evaluate()
    if (
        not math.isfinite(metrics["eval_loss"])
        or not math.isfinite(result.training_loss)
        or trainer.state.global_step < 1
    ):
        raise ValueError("Missing or non-finite SFT metrics")
    with tempfile.TemporaryDirectory(dir=run, prefix=".adapter-") as folder:
        destination = Path(folder) / "final"
        model.save_pretrained(str(destination), safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(destination)
        if not (destination / "adapter_model.safetensors").is_file():
            raise ValueError("최종 LoRA 파일이 저장되지 않았습니다.")
        saved = {
            "stage": "complete",
            "adapter": str(adapter),
            "step": trainer.state.global_step,
            "train": result.metrics,
            "validation": metrics,
            "trainable": sum(n for _, n in trainable),
            "weights": checksum(destination / "adapter_model.safetensors"),
            "contract": checksum(run / "training.json"),
        }
        write(destination / "fit-report.json", saved)
        destination.rename(adapter)
    write(status, saved)


def restore_alpha(model, contract):
    import torch
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.tuners.tuners_utils import check_target_module_exists
    from safetensors.torch import load_file

    folder = Path(contract["parent_adapter"])
    path = folder / "adapter_model.safetensors"
    if (
        checksum(path) != contract["parent_sha256"]
        or checksum(folder / "adapter_config.json") != contract["parent_config_sha256"]
    ):
        raise ValueError("Parent adapter changed before initialization")
    current = model.peft_config["default"]
    previous = LoraConfig.from_pretrained(str(folder), local_files_only=True)
    for key in (
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "use_dora",
        "use_rslora",
        "target_parameters",
        "rank_pattern",
        "alpha_pattern",
        "fan_in_fan_out",
        "lora_bias",
    ):
        if getattr(current, key, None) != getattr(previous, key, None):
            raise ValueError("Incompatible alpha adapter configuration: " + key)
    # Unsloth can save a more specific regex for the very same modules. Resolve both selectors
    # on the whole live backbone so an extra or missing layer is caught before any weights move.
    modules = [name for name, _ in model.get_base_model().named_modules() if name]

    def targets(config):
        return {name for name in modules if check_target_module_exists(config, name)}

    initialized, persisted = targets(current), targets(previous)
    if initialized != persisted or (not initialized and not previous.target_parameters):
        raise ValueError(
            f"Incompatible alpha target modules: added={sorted(initialized - persisted)[:5]}, "
            f"missing={sorted(persisted - initialized)[:5]}"
        )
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
    return {
        "sha256": contract["parent_sha256"],
        "tensors_verified": len(actual),
        "target_modules_verified": len(initialized),
        "optimizer": "new",
    }
