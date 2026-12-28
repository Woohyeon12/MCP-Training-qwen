"""Resolve one accepted adapter per process. GPU workers are managed externally."""

import os
from functools import lru_cache
from pathlib import Path

from settings import checksum, read
from training.cycles import verify_adapter


def _cycle_adapter(run, status):
    """Older runs kept the accepted adapter in its cycle and the receipt one level above it."""
    cycle = status.get("compare_cycle")
    if type(cycle) is not int or cycle < 1:
        raise ValueError("채택한 GRPO 주기를 확인하세요.")
    label = f"cycle-{cycle:02}"
    folder = run / label / "adapter"
    weights = folder / "adapter_model.safetensors"
    receipt = folder.parent / "receipt.json"
    files = (run / "selection.json", receipt, weights, folder / "adapter_config.json")
    if any(path.resolve() != path for path in files):
        raise ValueError("GRPO 주기 폴더의 실제 파일을 사용하세요.")
    selection = read(run / "selection.json")
    rows = selection.get("receipts") if isinstance(selection, dict) else None
    if not (
        isinstance(rows, list)
        and cycle <= len(rows) == status.get("cycles") == status.get("cycle")
        and selection.get("accepted") is True
        and selection.get("cycle") == cycle
        and selection.get("champion") == status.get("champion") == label
        and all(isinstance(r, dict) and r.get("cycle") == i for i, r in enumerate(rows, 1))
        and status.get("accepted") is rows[-1].get("accepted")
    ):
        raise ValueError("GRPO 학습 상태와 최종 채택 기록이 일치하지 않습니다.")

    # The last cycle may have lost to an earlier champion.
    chosen = rows[cycle - 1]
    if (
        chosen.get("accepted") is not True
        or any(r.get("accepted") is not False for r in rows[cycle:])
        or chosen != read(receipt)
        or not chosen.get("weights")
        or chosen.get("weights") != selection.get("grpo")
        or chosen.get("weights") == selection.get("parent")
    ):
        raise ValueError("GRPO 채택 주기의 검증 기록을 확인하세요.")
    digest = checksum(weights)
    if digest != chosen["weights"]:
        raise ValueError("채택 기록과 GRPO 가중치가 일치하지 않습니다.")
    return folder, cycle, digest


def adapter_contract(run: Path) -> dict:
    """Accept only the finished pipeline's selected adapter, never an intermediate cycle."""
    status = read(run / "status.json")
    if not isinstance(status, dict) or status.get("stage") != "complete":
        raise ValueError("완료된 GRPO 채택 기록이 필요합니다.")
    if "decision" in status:
        decision = status["decision"]
        if (
            not isinstance(decision, dict)
            or decision.get("selected") != "grpo"
            or decision.get("adapter", "grpo") != "grpo"
        ):
            raise ValueError("완료된 GRPO 채택 기록이 필요합니다.")
        folder = run / "grpo"
        cycle = decision.get("comparison_cycle")
        digest = verify_adapter(folder)
        if decision.get("weights", digest) != digest:
            raise ValueError("채택 기록과 GRPO 가중치가 일치하지 않습니다.")
    else:
        folder, cycle, digest = _cycle_adapter(run.resolve(), status)
    return {
        "cycle": cycle,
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
