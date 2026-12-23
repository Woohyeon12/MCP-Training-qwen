"""Use a frozen panel for both model evaluation and rescoring saved tool calls."""

import math
import time

from core.trajectory import teacher
from evaluation.metrics import compare
from settings import fingerprint, read, write
from training.reward import grade
from training.rollouts import response


def panel_id(cases):
    return fingerprint([(c["id"], c["question"], c.get("context"), c["gold"]) for c in cases])


def _rescore(case, row, weights):
    raw, finished, seconds = row["raw"], row["finished"], row["seconds"]
    if (
        type(finished) is not bool
        or not isinstance(raw, list)
        or not all(isinstance(item, str) for item in raw)
        or type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("Invalid saved response")
    return dict(
        id=case["id"], seconds=seconds, raw=raw, finished=finished, **grade(case, raw, finished, weights)
    )


def evaluate(actor, cases, run, tag, cfg, digest):
    """One greedy attempt per question. A cached prefix belongs to one model only."""
    path = run / "scores" / (tag + ".json")
    panel = panel_id(cases)
    saved = read(path) if path.exists() else {"model": digest, "panel": panel, "rows": []}
    if saved.get("panel", panel) != panel:
        raise ValueError("Changed evaluation panel")
    rows = saved["rows"]
    if saved["model"] != digest or [r["id"] for r in rows] != [c["id"] for c in cases[: len(rows)]]:
        raise ValueError("Stale evaluation " + tag)
    saved["panel"] = panel
    saved["rows"] = rows = [_rescore(c, row, cfg["reward"]) for c, row in zip(cases, rows)]
    for i, case in enumerate(cases[len(rows) :], len(rows) + 1):
        start = time.perf_counter()
        raw, end = response(actor.run(case, None))
        latency = round(time.perf_counter() - start, 4)
        rows.append(
            dict(
                id=case["id"],
                raw=raw,
                finished=end,
                seconds=latency,
                **grade(case, raw, end, cfg["reward"]),
            )
        )
        if i % cfg.get("schedule", {}).get("score_every", 10) == 0 or i == len(cases):
            write(path, saved)
            write(run / "status.json", {"stage": tag, "seen": i, "total": len(cases)})
    return rows


def replay_scores(cases, baseline, candidate, weights):
    """Ignore saved pass flags. Replay both models against exactly the same observations."""
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected a non-empty panel with distinct IDs")
    for case in cases:
        teacher(case)
    panel = panel_id(cases)

    def rescore(saved):
        if saved.get("panel", panel) != panel:
            raise ValueError("Changed evaluation panel")
        rows = saved["rows"]
        indexed = {r["id"]: r for r in rows}
        if len(rows) != len(indexed) or set(indexed) != {c["id"] for c in cases}:
            raise ValueError("Unpaired evaluation IDs")
        for case in cases:
            yield _rescore(case, indexed[case["id"]], weights)

    return compare(cases, list(rescore(baseline)), list(rescore(candidate)))
