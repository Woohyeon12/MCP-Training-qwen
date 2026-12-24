"""Read progress and aggregate scores without exposing prompts, IDs or model paths."""

import json
import math
import os
import re
import subprocess
from pathlib import Path

from settings import read

STAGES = {
    "loading_model",
    "training",
    "sampling",
    "cycle",
    "parent",
    "grpo",
    "candidate",
    "sft-validation",
    "sft-unseen",
    "grpo-validation",
    "grpo-unseen",
    "base-locked",
    "sft-locked",
    "grpo-locked",
    "complete",
    "failed",
}


def active_run():
    label = os.getenv("MCP_RUN_LABEL", "mcp.run")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise ValueError("Invalid Docker label name")
    labels = subprocess.check_output(
        [
            "docker",
            "ps",
            "--filter",
            "status=running",
            "--filter",
            f"label={label}",
            "--format",
            '{{json (.Label "' + label + '")}}',
        ],
        text=True,
        stderr=subprocess.PIPE,
        timeout=10,
    ).splitlines()
    if len(labels) != 1:
        raise ValueError("Expected one running container. Specify --run.")
    run = Path(json.loads(labels[0]))
    if not run.is_absolute() or run.resolve() != run:
        raise ValueError("Expected an absolute run directory without links")
    return run


def record(run, name):
    path = run / name
    if path.resolve() != path:
        raise ValueError("Refusing a linked run record")
    return read(path) if path.is_file() else None


def numbers(data, fields):
    if not isinstance(data, dict):
        raise ValueError("Expected a record")
    return {
        key: value
        for key, value in data.items()
        if key in fields and (type(value) is int or type(value) is float and math.isfinite(value))
    }


def progress(state):
    if state is None:
        return None
    stage = state["stage"]
    if stage not in STAGES:
        raise ValueError("Unknown training stage")
    fields = (
        "cases",
        "step",
        "total_steps",
        "loss",
        "seen",
        "total",
        "review",
        "cycle",
        "cycles",
        "batch",
        "active",
    )
    result = {"stage": stage, **numbers(state, fields)}
    if "decision" in state:
        decision = state["decision"]
        if decision["selected"] not in ("sft", "grpo"):
            raise ValueError("Unknown model")
        result["decision"] = {
            "selected": decision["selected"],
            **numbers(decision, ("comparison_cycle",)),
        }
    return result


def comparison(run):
    report = record(run, "comparison.json")
    if report is None:
        return None
    models = report["models"]["all"]
    paired = report["paired"]
    metrics = ("n", "correct", "served", "premature", "invalid", "median_seconds")
    return {
        "models": {name: numbers(models[name], metrics) for name in ("base", "sft", "grpo")},
        "paired": {
            name: numbers(paired[name], ("recovered", "lost", "delta_pp"))
            for name in ("base_to_sft", "sft_to_grpo", "base_to_grpo")
        },
    }


def status(run=None, compare=False):
    source = "explicit" if run is not None else "docker"
    run = run.expanduser().resolve() if run is not None else active_run()
    sft = progress(record(run, "sft/status.json"))
    training = progress(record(run, "status.json"))
    if not sft and not training:
        raise ValueError("No status available")
    result = {"source": source, "sft": sft, "training": training}
    if training and training["stage"] == "cycle":
        result["cycle"] = progress(record(run, f"cycle-{training['cycle']:02d}/status.json"))
    if compare:
        result["cycles"] = [
            {
                **numbers(row, ("cycle", "updates")),
                "accepted": row["accepted"],
                "before": numbers(row["before"], ("total", "correct", "reward")),
                "after": numbers(row["after"], ("total", "correct", "reward")),
            }
            for row in record(run, "cycles.json") or []
            if type(row["cycle"]) is int and type(row["accepted"]) is bool
        ]
        result["comparison"] = comparison(run) if training and training["stage"] == "complete" else None
    return result
