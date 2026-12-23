"""A small public test of data generation, isolation and training-only selection."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from core.trajectory import teacher
from evaluation.metrics import gate
from generation.build import build, patterns
from generation.dataset import cases, freeze
from settings import CONFIG, read
from training.dataset import export
from training.reward import probe, select


def chat(question):
    return freeze(question, [{"op": "answer"}])


class PipelineTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.test = self.home / "locked.json.gz"
        with gzip.open(self.test, "wt", encoding="utf8") as f:
            json.dump([dict(chat("회의에서 의견을 정리하는 방법"), id="held-out")], f)
        self.cfg = read(CONFIG)
        self.cfg.update(
            sizes={p: 1 for p in self.cfg["sizes"]},
            by_depth={"route": [1]},
            diversity={"minimum_graphs": 1, "sector_share": 0},
        )

    def test_generate_audit_and_export(self):
        spec = self.home / "topics.jsonl"
        spec.write_text(
            "".join(
                json.dumps({"split": k, "depth": 0, "stratum": "route", "brief": k}) + "\n"
                for k in ("train", "validation", "unseen", "pool")
            ),
            encoding="utf8",
        )
        data = self.home / "dataset"

        def model(job, port):
            return {"draft": {"q": "질문 " + job["id"], "steps": [{"op": "answer"}]}}

        with patch("generation.build.generate", side_effect=model) as gen:
            report = build(spec, data, self.test, self.cfg)
        self.assertEqual(gen.call_count, 4)
        self.assertEqual(report, read(data / "manifest.json"))
        self.assertEqual(report["parts"]["train"]["turns"], 2)
        self.assertFalse(list(data.glob("*.pending.jsonl")))
        out = export(cases(data / "train.json.gz"), self.home / "train")
        self.assertEqual(out["replayed"], 1)

    def test_holdout_cannot_enter_feedback_or_sampling(self):
        journal = self.home / "heldout.jsonl"
        journal.write_text('{"id":"test-item","errors":{"omission":1}}', encoding="utf8")
        with self.assertRaises(ValueError):
            patterns(journal)
        with self.assertRaises(ValueError):
            select(cases(self.test), [], self.cfg)

    def test_review_is_not_a_positive_sample(self):
        row = dict(chat("회의 준비"), id="pool-mcp-1")
        empty = probe(row, lambda _: ([""], False), self.cfg)
        self.assertEqual(empty["bucket"], "review")
        replies = [m["content"] for m in teacher(row) if m["role"] == "assistant"]
        good = probe(row, lambda _: (replies, True), self.cfg)
        self.assertEqual(good["bucket"], "retain")
        self.assertFalse(select([row], [empty], self.cfg)["ready"])

    def test_no_gain_retains_sft(self):
        stable = {"n": 2, "correct": 1, "served": 1, "premature": 0}
        split = {k: {"before": stable, "after": stable} for k in ["all", "deep"]}
        self.assertEqual(gate({"validation": split, "unseen": split})["selected"], "sft")
