"""CPU-only checks for policy sampling, cycle selection and the locked-panel boundary."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from core.replay import execute
from core.trajectory import teacher
from settings import CONFIG, checksum, read, write
from training.cycles import partitions, promoted, run_cycles, validate_schedule
from training.grpo import sample_group
from training.optimizer import make_batches, rollout_group
from training.pipeline import experiment


def draw(passed):
    return {
        "result": {"passed": passed, "reward": 1.0 if passed else 0.4},
        "events": [{"reward": 0.5}, {"reward": 1.0 if passed else -1.0}],
        "turns": [
            {"prompt": [1], "action": [2]},
            {"prompt": [1, 2, 3], "action": [4] if passed else [5]},
        ],
    }


class SamplingTest(TestCase):
    def test_one_batch_on_legacy_config_and_only_completed_action_is_positive(self):
        cfg = read(CONFIG)
        cfg.pop("schedule")
        cfg["grpo"]["group_size"] = 2
        row = example("pool-mcp-case")
        raw = [m["content"] for m in teacher(row) if m["role"] == "assistant"]

        def sample(case, seeds):
            self.assertEqual(len(seeds), 2)
            good, bad = draw(True), draw(False)
            for d, replies in ((good, raw), (bad, [raw[0], "{}"])):
                d["events"] = [dict(raw=text, finished=True) for text in replies]
            return [good, bad]

        groups, log = rollout_group(SimpleNamespace(siblings=sample), row, 0, cfg)
        self.assertTrue(log["used"])
        self.assertEqual(log["passes"], 1)
        self.assertEqual(len(groups), 2)
        self.assertGreater(groups[0]["turns"][0]["advantage"], 0)
        self.assertLess(groups[1]["turns"][0]["advantage"], 0)

    def test_retry_stops_at_signal_and_credits_only_distinct_actions(self):
        def sample(start, size):
            return [draw(i == 3) for i in range(start, start + size)]

        siblings, group = sample_group(sample, 2, {"sample_targets": [2, 4, 8]})
        self.assertEqual(len(siblings), 4)
        self.assertEqual(len(group), 4)
        self.assertTrue(all(len(d["turns"]) == 1 for d in group))
        for d in group:
            turn = d["turns"][0]
            self.assertEqual(turn["advantage"] > 0, turn["action"] == [4])

    def test_no_credit_for_all_wrong_or_all_correct(self):
        for passed, attempts in ((False, 7), (True, 2)):
            nodes, group = sample_group(
                lambda _, size: [draw(passed) for _ in range(size)], 2, {"sample_targets": [2, 7]}
            )
            self.assertFalse(group)
            self.assertEqual(len(nodes), attempts)


def example(uid):
    steps = [{"op": "answer"}]
    return dict(id=uid, question=uid, depth=0, nodes=steps, gold=execute(steps, None), evidence={})


class CycleTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.cfg = read(CONFIG)
        self.cfg.update(cohort={"arguments": 3, "retain": 1})
        self.cfg["sizes"]["validation"] = 6
        self.cfg["schedule"]["cycles"] = 3
        self.selected = {"arguments": [f"pool-mcp-{i}" for i in range(3)], "retain": ["pool-mcp-3"]}
        self.validation = [example(f"val-{i}") for i in range(6)]
        self.parents = []

    def test_partitions_are_complete_reproducible_and_private(self):
        validate_schedule(self.cfg)
        shards = partitions(self.selected, self.validation, self.cfg)
        self.assertEqual(shards, partitions(self.selected, self.validation, self.cfg))
        self.assertCountEqual(
            [uid for shard, _ in shards for ids in shard.values() for uid in ids],
            self.selected["arguments"] + self.selected["retain"],
        )
        self.assertCountEqual([row for _, fold in shards for row in fold], self.validation)
        self.selected["retain"] = ["val-0"]
        with self.assertRaises(ValueError):
            partitions(self.selected, self.validation, self.cfg)

    def test_bad_schedules_and_reward_regression_are_blocked(self):
        policy = self.cfg["schedule"]
        baseline = {"total": 3, "correct": 1, "reward": 0.8}
        self.assertFalse(promoted(baseline, dict(baseline, correct=2, reward=0.7), policy))
        for changes in ({"cycles": 4}, {"sample_targets": [4, 2]}, {"checkpoint_every": 0}):
            with self.assertRaises(ValueError):
                validate_schedule(dict(self.cfg, schedule={**policy, **changes}))

    def test_batches_are_disjoint_and_exclude_holdouts(self):
        ids = {uid: {} for values in self.selected.values() for uid in values}
        self.cfg["grpo"].update(gradient_accumulation=2, epochs=1)
        batches = make_batches(self.selected, ids, self.cfg)
        self.assertEqual([len(batch) for batch, _ in batches], [2, 1])
        self.assertCountEqual([uid for batch, anchors in batches for uid in batch + anchors], ids)
        self.selected["retain"] = ["test-item"]
        with self.assertRaises(ValueError):
            make_batches(self.selected, {**ids, "test-item": {}}, self.cfg)

    def fit(self, shard, out, parent):
        self.parents.append(parent)
        write(out / "updates.json", [{"update": {"gradient": 1}, "observed": {}}])
        candidate = out / "grpo"
        candidate.mkdir()
        path = candidate / "adapter_model.safetensors"
        path.write_text(out.name, encoding="utf8")
        write(candidate / "receipt.json", {"weights": checksum(path), "parent": parent})

    @staticmethod
    def restore(path):
        return "sft" if path.name == "adapter" else checksum(path / "adapter_model.safetensors")

    def cycles(self, score):
        return run_cycles(
            self.run, self.cfg, self.selected, self.validation, "sft", self.restore, self.fit, score
        )

    def test_interruption_resume_and_rejected_challenger(self):
        def score(rows, folder, tag, digest):
            if folder.name == "cycle-02" and tag == "candidate" and len(self.parents) == 2:
                self.parents.append("interrupted")
                raise RuntimeError("pause")
            passed = tag == "candidate" and folder.name == "cycle-01"
            return [dict(passed=passed, reward=float(passed)) for _ in rows]

        with self.assertRaisesRegex(RuntimeError, "pause"):
            self.cycles(score)
        best = self.cycles(score)
        self.assertEqual(best["cycle"], 1)
        self.assertEqual(self.parents, ["sft", best["weights"], "interrupted", best["weights"]])
        self.assertEqual(self.cycles(score), best)
        self.assertEqual(len(self.parents), 4)
        (self.run / "cycle-01/grpo/adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.cycles(score)

    def test_no_gradients_never_produces_a_challenger(self):
        self.fit = lambda shard, out, parent: write(out / "updates.json", [{"update": None}])
        with self.assertRaisesRegex(ValueError, "No informative"):
            self.cycles(lambda rows, *_: [dict(passed=True, reward=1) for _ in rows])
        self.assertFalse((self.run / "grpo").exists())

    def test_locked_test_opens_after_candidate_selection(self):
        job = {"config": self.cfg, "data": "data", "locked": "test.json.gz", "base_model": "base"}

        def data(path):
            if path.name == "test.json.gz":
                decision = read(self.run / "validation.json")["decision"]
                self.assertEqual(decision["selected"], "sft")
            if path.name == "validation.json.gz":
                return self.validation
            return [example(path.name)]

        def mine(actor, pool, run, cfg):
            write(run / "selection.json", {"selected": self.selected, "seen": 4})
            return self.selected

        def answer(case, _):
            events = [
                {"raw": message["content"], "finished": True}
                for message in teacher(case)
                if message["role"] == "assistant"
            ]
            return {"events": events}

        def update(actor, shard, pool, out, cfg, parent):
            self.fit(shard, out, parent)

        actor = SimpleNamespace(run=answer, model=SimpleNamespace(disable_adapter=nullcontext))
        with (
            patch("training.pipeline.read_cases", data),
            patch("training.pipeline.mine", mine),
            patch("training.pipeline.update", update),
        ):
            experiment(self.run, job, actor, self.restore)
        status = read(self.run / "status.json")
        self.assertEqual(status["decision"]["adapter"], "sft/adapter")
        self.assertFalse(status["deployed"])
        self.assertTrue((self.run / "comparison.json").is_file())
