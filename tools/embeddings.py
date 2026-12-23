"""BGE-M3 dense retrieval. Only vectors of company descriptions persist in process."""

import hashlib
import os
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from .config import EMBEDDINGS

LOCK = threading.Lock()
CACHE = OrderedDict()


def model_path():
    override = os.getenv("MCP_EMBED_MODEL") or os.getenv("KTL_EMBED_MODEL")
    if override:
        return Path(override).expanduser()
    path = Path(EMBEDDINGS["model"]).expanduser()
    # Retain the legacy remote worker's home directory fallback for relative paths.
    home_model = Path.home() / path
    return home_model if not path.exists() and home_model.is_dir() else path


@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = model_path()
    requested = os.getenv("MCP_EMBED_DEVICE", EMBEDDINGS["device"])
    if requested not in {"cpu", "cuda", "auto"}:
        raise ValueError("Embedding device must be cpu, cuda or auto")
    use_gpu = requested == "cuda" or (requested == "auto" and os.getenv("CUDA_VISIBLE_DEVICES"))
    device = "cpu"
    if (
        use_gpu
        and torch.cuda.is_available()
        and torch.cuda.mem_get_info()[0] > EMBEDDINGS["minimum_gpu_memory_gib"] * 1024**3
    ):
        device = "cuda:0"
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = EMBEDDINGS["cpu_threads" if device == "cpu" else "gpu_threads"]
    torch.set_num_threads(min(threads, max(1, cores // 2)))
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=dtype).to(device).eval()
    return tokenizer, model, torch


def embed(items, save):
    tok, model, torch = load()
    keys = [hashlib.sha256(x.encode()).digest() for x in items]
    # A description can belong to several companies. Encode distinct texts once and
    # group similar lengths so a long row does not pad a whole batch of short rows.
    vectors = {key: CACHE[key] for key in keys if key in CACHE}
    missing = sorted(
        {key: i for i, key in enumerate(keys) if key not in vectors}.values(),
        key=lambda i: len(items[i]),
    )
    batch_size = EMBEDDINGS["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(missing), batch_size):
            ids = missing[start : start + batch_size]
            batch = tok(
                [items[i] for i in ids],
                padding=True,
                truncation=True,
                max_length=EMBEDDINGS["max_tokens"],
                return_tensors="pt",
            )
            output = model(**batch.to(model.device)).last_hidden_state[:, 0, :]
            norm = torch.nn.functional.normalize(output.float(), dim=-1).cpu()
            for i, v in zip(ids, norm):
                vectors[keys[i]] = v
                if save:
                    CACHE[keys[i]] = v.clone()
                    if len(CACHE) > EMBEDDINGS["cache_size"]:
                        CACHE.popitem(last=False)
    return torch.stack([vectors[key] for key in keys])


def describe(row):
    return " ".join(
        str(row.get(k) or "") for k in ("sector", "business", "title", "keyword", "abstract", "body")
    ).strip()[:1000]


def similar(query, rows, k):
    pool = [r for r in rows if describe(r)]
    if not pool or not query.strip():
        return []
    with LOCK:
        features = embed([describe(r) for r in pool], "company" in pool[0] and "title" not in pool[0])
        scores = features.mv(embed([query], False)[0]).tolist()
    return [
        dict(pool[i], score=round(scores[i], 6))
        for i in sorted(range(len(pool)), key=lambda i: -scores[i])[:k]
    ]
