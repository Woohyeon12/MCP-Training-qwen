"""Resolve one accepted adapter per process. GPU workers are managed externally."""

import os
from functools import lru_cache
from pathlib import Path

from settings import checksum, read
from training.cycles import verify_adapter


def adapter_contract(run: Path) -> dict:
    """Accept only the finished pipeline's selected adapter, never an intermediate cycle."""
    status = read(run / "status.json")
    decision = status.get("decision") if isinstance(status, dict) else None
    if (
        not isinstance(decision, dict)
        or status.get("stage") != "complete"
        or decision.get("selected") != "grpo"
        or decision.get("adapter", "grpo") != "grpo"
    ):
        raise ValueError("완료된 GRPO 채택 기록이 필요합니다.")
    folder = run / "grpo"
    digest = verify_adapter(folder)
    if decision.get("weights", digest) != digest:
        raise ValueError("채택 기록과 GRPO 가중치가 일치하지 않습니다.")
    return {
        "cycle": decision.get("comparison_cycle"),
        "parent_adapter": str(folder),
        "parent_sha256": digest,
        "parent_config_sha256": checksum(folder / "adapter_config.json"),
    }


@lru_cache(maxsize=1)
def selected_adapter() -> dict:
    path = os.environ.get("KTL_CHAT_GRPO_RUN")
    if not path:
        raise ValueError("KTL_CHAT_GRPO_RUN 설정을 확인하세요.")
    return adapter_contract(Path(path).expanduser().resolve())


def load_adapter(model) -> str:
    """Call on a freshly initialized model in the worker before publishing its adapter ID."""
    from training.sft import restore_alpha

    restored = restore_alpha(model, selected_adapter())
    model.eval()
    return restored["sha256"]
