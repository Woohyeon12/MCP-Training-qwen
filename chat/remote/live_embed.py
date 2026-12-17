"""BGE-M3 dense retrieval. Only vectors of company descriptions persist in process."""

from collections import OrderedDict
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import threading

LOCK = threading.Lock()
CACHE = OrderedDict()


@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = Path(os.getenv("KTL_EMBED_MODEL", Path.home() / "models/bge-m3"))
    device = "cpu"
    if (
        bool(os.environ.get("CUDA_VISIBLE_DEVICES"))
        and torch.cuda.is_available()
        and torch.cuda.mem_get_info()[0] > 6 * 1024**3
    ):
        device = "cuda:0"
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    torch.set_num_threads(min(8 if device == "cpu" else 4, max(1, cores // 2)))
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
        {key: i for i, key in enumerate(keys) if key not in vectors}.values(), key=lambda i: len(items[i])
    )
    with torch.inference_mode():
        for start in range(0, len(missing), 48):
            ids = missing[start : start + 48]
            batch = tok(
                [items[i] for i in ids], padding=True, truncation=True, max_length=192, return_tensors="pt"
            )
            output = model(**batch.to(model.device)).last_hidden_state[:, 0, :]
            norm = torch.nn.functional.normalize(output.float(), dim=-1).cpu()
            for i, v in zip(ids, norm):
                vectors[keys[i]] = v
                if save:
                    CACHE[keys[i]] = v.clone()
                    if len(CACHE) > 6500:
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
