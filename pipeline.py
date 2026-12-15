"""Manage the published Qwen MCP data generation, training and evaluation stages."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from tools import datasets


def launch(args):
    stage = datasets.layout()["stages"][args.stage]
    if isinstance(stage, str):
        stage = {"entry": stage}
    entry = datasets.destination(args.work.resolve(), stage["entry"])
    flags = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    command = [args.python, "-B", str(entry), *stage.get("args", []), *flags]
    if args.show:
        print(shlex.join(command))
        return 0
    if not entry.is_file():
        raise FileNotFoundError(f"Restore the data and code into --work first: {entry}")
    env = os.environ.copy()
    base = args.work.resolve() / datasets.PROJECT
    paths = [str(base / folder) for folder in ("src", "refinement", "ops")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(command, cwd=entry.parent, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check", help="Validate the public checkout without data or a GPU")
    for action, desc in (("verify", "Check the private release and its archives"),
                         ("restore", "Reconstruct the native execution layout"),
                         ("score", "Regrade saved responses on CPU")):
        cmd = sub.add_parser(action, help=desc)
        cmd.add_argument("--data", type=Path, required=True)
        if action == "restore":
            cmd.add_argument("--work", type=Path, required=True)
        if action == "score":
            cmd.add_argument("--predictions", type=Path, help="Complete JSONL or JSONL.GZ; defaults to saved alpha")
    run = sub.add_parser("run", help="Run a generation, training or evaluation stage after restore")
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--show", action="store_true", help="Print the resolved command without running it")
    run.add_argument("--python", default=sys.executable, help="Interpreter for the native stage")
    run.add_argument("stage", choices=sorted(datasets.layout()["stages"]))
    run.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments for the native stage, after --")
    args = parser.parse_args()
    if args.action == "run":
        return launch(args)
    if args.action == "check":
        result = datasets.check_public()
    elif args.action == "score":
        from tools.score import replay
        result = replay(args.data, args.predictions)
    else:
        result = datasets.verify(args.data, getattr(args, "work", None))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
