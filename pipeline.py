"""Command line entry point. Heavy training and MCP imports stay in their own process."""

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from settings import CONFIG, HOME, checksum, fingerprint, read, write


def arguments():
    parser = argparse.ArgumentParser(description="MCP data, policy learning and serving")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("serve", help="Run the read-only stdio MCP server")
    chat = actions.add_parser("mcp", help="Forward a request to the desktop MCP client")
    chat.add_argument("argv", nargs=argparse.REMAINDER)
    status = actions.add_parser(
        "status",
        help="Read progress from a run or one labeled container",
        description="Without --run, read one mcp.run Docker label (override with MCP_RUN_LABEL).",
    )
    status.add_argument("--run", type=Path, help="Experiment directory (skips Docker discovery)")
    status.add_argument("--compare", action="store_true", help="Include aggregate comparison scores")
    evaluation = actions.add_parser("evaluate", help="Compare two saved score files on frozen evidence")
    for flag in ("--panel", "--baseline", "--candidate"):
        evaluation.add_argument(flag, type=Path, required=True)
    for name in ("generate", "audit", "export", "sft", "grpo", "train"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--data", type=Path, required=True, help="Directory of private frozen splits")
        cmd.add_argument("--test", type=Path, required=True, help="Independent locked test.json.gz")
        if name == "generate":
            cmd.add_argument("--briefs", type=Path, required=True)
            cmd.add_argument(
                "--feedback", type=Path, help="Training-pool probes.jsonl from a previous run"
            )
        if name == "export":
            cmd.add_argument("--output", type=Path, required=True)
        if name in {"sft", "grpo", "train"}:
            cmd.add_argument("--base", type=Path, required=True, help="Local Qwen MoE model directory")
            cmd.add_argument("--run", type=Path, required=True, help="One directory per experiment")
    return parser.parse_args()


def bind_run(args, cfg, manifest):
    base = args.base.resolve()
    if not (base / "config.json").is_file():
        raise ValueError("Expected a local model with config.json")
    run = args.run.resolve()
    job = {
        "data": str(args.data.resolve()),
        "locked": str(args.test.resolve()),
        "base_model": str(base),
        "manifest": fingerprint(manifest),
        "model_config": checksum(base / "config.json"),
        "config": {k: deepcopy(v) for k, v in cfg.items() if k not in {"generation", "serve", "chat"}},
    }
    record = run / "job.json"
    if record.exists():
        saved = read(record)
        if "schedule" not in saved["config"]:
            # Resume pre-schedule runs only with the original single-pass contract.
            for key in ("schedule", "tools", "evaluation", "execution"):
                job["config"].pop(key, None)
        if job != saved:
            raise ValueError("Changed dataset, model or parameters. Use a new run directory")
    elif args.action == "grpo":
        raise ValueError("Run SFT first")
    elif run.exists() and any(run.iterdir()):
        raise ValueError("Refusing to overwrite unrelated outputs")
    else:
        write(record, job)
    return run, job


def fit(args, cfg, report):
    if args.action == "train":
        # Release every CUDA allocation between stages, including fused kernel buffers.
        flags = ["--data", args.data, "--test", args.test, "--base", args.base, "--run", args.run]
        for phase in ("sft", "grpo"):
            subprocess.run([sys.executable, HOME / "pipeline.py", phase, *flags], check=True)
        return
    run, job = bind_run(args, cfg, report)
    import unsloth  # noqa: F401 - patch before importing Transformers and PEFT

    if args.action == "sft":
        from transformers import AutoTokenizer

        from training.dataset import prepare
        from training.sft import train

        root = run / "sft"
        if not (root / "training.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(job["base_model"], local_files_only=True)
            prepare(tokenizer, args.data, root, cfg, job["base_model"])
        train(SimpleNamespace(run=root), read(root / "training.json"))
    else:
        if not (run / "sft/adapter/fit-report.json").is_file():
            raise ValueError("Missing completed SFT adapter")
        from training.pipeline import execute

        execute(run, job)


def main():
    args = arguments()
    if args.action == "mcp":
        result = subprocess.run(["node", "cli.mjs", *args.argv], cwd=HOME / "chat")
        raise SystemExit(result.returncode)
    if args.action == "status":
        from training.status import status

        try:
            report = status(args.run, args.compare)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError):
            raise SystemExit("Cannot read one run. Specify --run and check its status files.") from None
        print(json.dumps(report, indent=2))
        return
    if args.action == "serve":
        from serving.server import mcp

        mcp.run(transport="stdio")
        return
    from generation.dataset import audit, cases

    cfg = read(CONFIG)
    if args.action == "evaluate":
        from evaluation.runner import replay_scores

        report = replay_scores(
            cases(args.panel), read(args.baseline), read(args.candidate), cfg["reward"]
        )
    elif args.action == "generate":
        from generation.build import build

        report = build(args.briefs, args.data, args.test, cfg, args.feedback)
    else:
        report = audit(args.data, args.test, cfg)
        if args.action == "export":
            from training.dataset import export

            for part in ("train", "validation"):
                export(cases(args.data / f"{part}.json.gz"), args.output / part)
        elif args.action in {"train", "sft", "grpo"}:
            receipt = args.data / "manifest.json"
            if not receipt.is_file():
                raise ValueError("No source manifest. Keep the original manifest with the frozen splits")
            saved = read(receipt)
            if "locked_sha256" in saved:
                if saved["locked_sha256"] != report["parts"]["test"]["sha256"]:
                    raise ValueError("Changed test panel")
                for part in ("train", "validation", "pool", "unseen"):
                    if saved["sha256"][part + ".json.gz"] != report["parts"][part]["sha256"]:
                        raise ValueError("Changed data split: " + part)
            elif saved != report:
                raise ValueError("Unknown or changed dataset manifest")
            fit(args, cfg, report)
            return
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
