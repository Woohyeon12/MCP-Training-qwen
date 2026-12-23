"""Pack complete conversations, supervising only assistant JSON and its EOS."""

import gzip
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from struct import pack

from core.schema import FIELDS
from core.trajectory import compact, instruction, teacher
from settings import checksum, write


def pack_chat(tok, history, context_limit, generation_limit):
    text = tok.apply_chat_template(
        history, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > context_limit:
        raise ValueError(f"Trajectory exceeds context: {len(ids)}")
    offsets = [i for i, _ in enc["offset_mapping"]]
    spans = []
    for i, m in enumerate(history):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(
            history[:i], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        start = bisect_left(offsets, len(prefix))
        answer = m["content"] + tok.eos_token
        end = bisect_left(offsets, len(prefix) + len(answer))
        if (
            not text.startswith(prefix + answer)
            or start >= end
            or offsets[start] != len(prefix)
            or ids[end - 1] != tok.eos_token_id
            or end - start > generation_limit
            or tok.decode(ids[start:end], skip_special_tokens=False) != answer
        ):
            raise ValueError(f"Label alignment, EOS or generation limit at turn {i} ({end - start})")
        spans.append([start, end])
    if not spans or len(spans) * 2 != len(history) - 1:
        raise ValueError("Missing assistant turn")
    return ids, spans


def anchors(tok, row, cfg):
    ids, spans = pack_chat(tok, teacher(row), cfg["sft"]["max_length"], cfg["probe"]["max_new_tokens"])
    return [{"prompt": ids[:a], "action": ids[a:b]} for a, b in spans]


def export(cases, path, *, tok=None, cfg=None):
    """Local review files and the tokenized server release use exactly the same histories."""
    from contextlib import ExitStack

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    index = []
    counts, turns, actions = Counter(), Counter(), Counter()
    peak = 0
    with ExitStack() as stack:
        out = stack.enter_context(
            gzip.open(str(path) + ".messages.jsonl.gz", "wt", encoding="utf8", compresslevel=5)
        )
        if tok is not None:
            stream = stack.enter_context(open(str(path) + ".i32", "wb"))
        for row in cases:
            history = teacher(row)
            labels = [i for i, m in enumerate(history) if m["role"] == "assistant"]
            turns[len(labels)] += 1
            counts[row["depth"]] += 1
            actions.update(x["op"] for x in row["nodes"])
            out.write(
                compact({"id": row["id"], "messages": history, "supervised_message_indices": labels})
                + "\n"
            )
            if tok is not None:
                ids, spans = pack_chat(
                    tok, history, cfg["sft"]["max_length"], cfg["probe"]["max_new_tokens"]
                )
                index.append(
                    {
                        "id": row["id"],
                        "offset": stream.tell() // 4,
                        "length": len(ids),
                        "label_spans": spans,
                    }
                )
                stream.write(pack(f"<{len(ids)}i", *ids))
                peak = max(peak, max(end - start for start, end in spans))
    report = {
        "n": sum(turns.values()),
        "depth": counts,
        "turns": turns,
        "assistant_turns": sum(k * v for k, v in turns.items()),
        "action_counts": actions,
        "operations": len(FIELDS),
        "replayed": sum(turns.values()),
    }
    if tok is not None:
        write(str(path) + ".index.json", index)
        report.update(
            longest=max(r["length"] for r in index),
            max_target=peak,
            tokens_sha256=checksum(str(path) + ".i32"),
            index_sha256=checksum(str(path) + ".index.json"),
        )
    return report


def prepare(tok, root, run, cfg, base):
    from settings import fingerprint

    data = run / "sft-data"
    ready = {
        "protocol": "trajectory",
        "max_length": cfg["sft"]["max_length"],
        "splits": {},
        "truncated": 0,
        "source": checksum(root / "manifest.json"),
        "instruction": fingerprint(instruction()),
    }
    for part, name in (("train", "train"), ("validation", "val")):
        with gzip.open(root / (part + ".json.gz"), "rt", encoding="utf8") as f:
            rows = json.load(f)
        ready["splits"][name] = export(rows, data / name, tok=tok, cfg=cfg)
    write(data / "READY.json", ready)
    policy = cfg.get("schedule", {})
    parameters = {**cfg["sft"], "seed": cfg["seed"]}
    if policy:
        parameters.update(policy["sft"], max_grad_norm=policy["max_grad_norm"])
    write(
        run / "training.json",
        {
            "base_model": base,
            "parameters": parameters,
            "dataset_sha256": checksum(data / "READY.json"),
        },
    )
