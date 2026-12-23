"""No network, model or private dataset is needed for these checks."""

import asyncio
import gzip
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from core.executor import remap
from core.replay import normalized
from core.schema import decode
from core.trajectory import teacher
from evaluation.runner import evaluate, panel_id, replay_scores
from generation.dataset import freeze
from pipeline import bind_run
from serving.server import mcp
from settings import CONFIG, HOME, read, write
from tools.config import TOOLS


class ExecutionTest(TestCase):
    def test_mcp_rejects_unknown_or_coerced_arguments_before_reading(self):
        with patch("tools.store.Store.__init__", side_effect=AssertionError("DB opened")):
            for args in ({"names": ["가"], "typo": 5}, {"names": "가"}):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    asyncio.run(mcp.call_tool("company_info", args))
        self.assertTrue(
            all(t.inputSchema["additionalProperties"] is False for t in asyncio.run(mcp.list_tools()))
        )

    def test_step_edges_and_public_plan_contract(self):
        self.assertEqual(remap({"from": 2, "right": 4}, {2: 1, 4: 2}), {"from": 1, "right": 2})
        self.assertEqual(remap({"requires": [4, 2]}, {2: "a", 4: "b"}), {"requires": ["b", "a"]})
        with patch.dict(TOOLS, default_limit=2):
            self.assertEqual(normalized({"op": "papers", "term": "소재"})["limit"], 2)
        for plan in (
            '{"steps":[{"op":"answer"}]}',
            '{"steps":[{"op":"news","term":"a","term":"b"}]}',
            '{"steps":[{"op":"news","term":"a","requires":[1]}]}',
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                decode(plan)

    def test_training_resume_checks_training_parameters_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "config.json", {})
            args = SimpleNamespace(
                base=root, run=root / "run", data=root, test=root / "locked", action="sft"
            )
            config = read(CONFIG)
            _, job = bind_run(args, config, {})
            config["chat"]["port"] += 1
            self.assertEqual(bind_run(args, config, {})[1], job)
            config["schedule"]["cycles"] += 1
            with self.assertRaises(ValueError):
                bind_run(args, config, {})
            self.assertEqual(read(root / "run/job.json"), job)

    def test_rescore_replays_actions_and_never_trusts_pass_flags(self):
        case = dict(freeze("회의 순서를 제안해 줘", [{"op": "answer"}]), id="heldout")
        turns = [m["content"] for m in teacher(case) if m["role"] == "assistant"]
        good = {"id": "heldout", "seconds": 1.5, "raw": turns, "finished": True, "passed": False}
        bad = dict(good, raw=turns[:-1], passed=True)
        weights = read(CONFIG)["reward"]
        for invalid in (
            {"rows": []},
            {"rows": [good, good]},
            {"rows": [good], "panel": "other"},
            {"rows": [dict(good, seconds=-1)]},
            {"rows": [dict(good, finished="false")]},
        ):
            with self.assertRaises(ValueError):
                replay_scores([case], {"rows": [good]}, invalid, weights)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "scores/held.json", {"rows": [bad], "model": "same", "panel": panel_id([case])})
            cached = evaluate(None, [case], root, "held", read(CONFIG), "same")
            self.assertFalse(cached[0]["passed"])
            self.assertEqual(cached[0]["seconds"], bad["seconds"])
            panel = root / "panel.json.gz"
            with gzip.open(panel, "wt", encoding="utf8") as out:
                json.dump([case], out)
            before, after = root / "before.json", root / "after.json"
            write(before, {"rows": [bad]})
            write(after, {"rows": [good], "panel": panel_id([case])})
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(HOME / "pipeline.py"),
                    "evaluate",
                    "--panel",
                    str(panel),
                    "--baseline",
                    str(before),
                    "--candidate",
                    str(after),
                ],
                check=True,
                capture_output=True,
                encoding="utf8",
                timeout=30,
            )
            summary = json.loads(result.stdout)["all"]
            self.assertEqual(summary["before"]["correct"], 0)
            self.assertEqual(summary["after"]["correct"], 1)
            self.assertEqual(summary["recovered"], ["heldout"])
            self.assertEqual(read(before), {"rows": [bad]})
