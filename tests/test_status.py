"""CLI checks with temporary records and no model, Docker daemon or network."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pipeline import main
from settings import HOME, write
from training.status import status


class StatusTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        write(self.run / "sft/status.json", dict(stage="training", step=4, total_steps=12, loss=0.8))

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", HOME / "pipeline.py", "status", "--run", self.run, *args],
            text=True,
            capture_output=True,
            timeout=10,
        )

    def test_explicit_sft_and_current_cycle(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["sft"]["step"], 4)
        write(self.run / "status.json", dict(stage="cycle", cycle=2, cycles=3, parent="hidden"))
        write(self.run / "cycle-02/status.json", dict(stage="grpo", batch=2, total=5, active=1))
        score = dict(total=3, correct=1, reward=0.4, ids=["hidden"])
        write(self.run / "cycles.json", [dict(cycle=1, accepted=False, before=score, after=score)])
        data = status(self.run, compare=True)
        self.assertEqual(data["source"], "explicit")
        self.assertEqual(data["cycle"]["batch"], 2)
        self.assertFalse(data["cycles"][0]["accepted"])
        self.assertIsNone(data["comparison"])
        self.assertNotIn("hidden", json.dumps(data))

    def test_completed_comparison_excludes_private_fields(self):
        decision = dict(selected="sft", comparison_cycle=2, weights="hidden")
        write(self.run / "status.json", dict(stage="complete", decision=decision, reason="hidden"))
        write(self.run / "sft/status.json", dict(stage="complete", adapter=str(self.run)))
        models = {k: dict(n=3, correct=2, raw=["hidden"]) for k in ("base", "sft", "grpo")}
        pairs = {k: dict(recovered=2, lost=1) for k in ("base_to_sft", "sft_to_grpo", "base_to_grpo")}
        write(self.run / "comparison.json", dict(models={"all": models}, paired=pairs, notes="hidden"))
        (self.run / "comparison.md").write_text("hidden", encoding="utf-8")
        result = self.cli("--compare")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["training"]["decision"], dict(selected="sft", comparison_cycle=2))
        self.assertEqual(data["comparison"]["models"]["grpo"]["correct"], 2)
        self.assertEqual(data["comparison"]["paired"], pairs)
        self.assertNotIn("hidden", result.stdout)
        self.assertNotIn(self.run.name, result.stdout)

    @patch.dict("os.environ", MCP_RUN_LABEL="example.run")
    @patch("training.status.subprocess.check_output")
    def test_running_container_must_be_unique_and_absolute(self, docker):
        one = json.dumps(str(self.run))
        docker.return_value = one
        self.assertEqual(status()["source"], "docker")
        command = docker.call_args.args[0]
        self.assertIn("status=running", command)
        self.assertIn("label=example.run", command)
        for listing in ("", one + "\n" + one, json.dumps("relative")):
            with self.subTest(listing=listing), self.assertRaises(ValueError):
                docker.return_value = listing
                status()

    def test_invalid_record_hides_private_details(self):
        write(self.run / "status.json", dict(stage="hidden"))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("hidden", result.stderr)
        self.assertNotIn(self.run.name, result.stderr)

    @patch("pipeline.subprocess.run")
    def test_desktop_cli_forwards_args_and_exit_code(self, launch):
        launch.return_value.returncode = 3
        args = ["ask", "a question", "--model", "base"]
        with patch("sys.argv", ["pipeline.py", "mcp", *args]), self.assertRaises(SystemExit) as exc:
            main()
        self.assertEqual(exc.exception.code, 3)
        launch.assert_called_once_with(["node", "cli.mjs", *args], cwd=HOME / "chat")
