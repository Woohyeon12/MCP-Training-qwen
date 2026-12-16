"""CPU regression checks for experiment A actions under the current operation schema."""

import json
import unittest
from types import SimpleNamespace

from core.replay import execute
from core.trajectory import LIVE_FIELDS, Session, compact, instruction, teacher
from settings import CONFIG, read
from training.pipeline import response, score_draw
from training.rollouts import TrajectoryActor
from training.scoring import grade

CFG = read(CONFIG)


def case():
    steps = [
        {"op": "companies", "names": ["회사 가"]},
        {"op": "filings", "from": 1},
        {"op": "paper_count", "years": [2021, 2022]},
        {"op": "join", "from": 2, "right": 3, "key": "year", "how": "inner"},
        {"op": "summary", "from": 4, "target": "table"},
    ]
    data = {}

    def read_source(key, node, parents):
        if node["op"] == "companies":
            rows = [{"code": "101010", "company": "회사 가"}]
        else:
            rows = [{"year": 2021, "count": 2}, {"year": 2022, "count": 7}]
        data[key] = rows
        return rows

    return {
        "id": "pool-mcp-01",
        "question": "두 표를 연도로 연결해 요약",
        "nodes": steps,
        "depth": 4,
        "gold": execute(steps, read_source),
        "evidence": data,
    }


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.row = case()
        self.history = teacher(self.row)
        self.turns = [json.loads(m["content"]) for m in self.history if m["role"] == "assistant"]

    def check(self, expected):
        mark = grade(self.row, list(map(compact, self.turns)), True, CFG["reward"])
        self.assertEqual(mark["kind"], expected)
        self.assertEqual(mark["passed"], expected == "correct")
        if expected == "correct":
            self.assertEqual(len(mark["turn_rewards"]), len(self.turns))
        else:
            self.assertLess(mark["reward"], 1)

    def test_contract_and_frontier(self):
        self.assertEqual(
            set(LIVE_FIELDS),
            set(json.loads(instruction().split("동작별 설명·허용 인수 ")[1].splitlines()[0])),
        )
        self.assertEqual(
            [t["update"]["execute"] for t in self.turns], [["r1", "r3"], ["r2"], ["r4"], ["r5"], []]
        )
        self.assertEqual(self.turns[0]["plan"][3]["after"], ["r2", "r3"])
        self.assertNotIn("101010", compact(self.history[:3]))
        self.assertIn("101010", self.history[3]["content"])
        self.assertNotIn("steps", self.turns[0])
        self.assertNotIn("plan", self.turns[1])
        self.check("correct")

    def test_no_observation_before_call(self):
        self.turns[0]["update"]["done"] = ["r1"]
        self.check("dependency")

    def test_wrong_pointer(self):
        self.turns[1]["update"]["evidence"][0]["pointer"] = "/rows/99/code"
        self.check("dependency")

    def test_wrong_result(self):
        self.turns[1]["update"]["evidence"][0]["call_id"] = "t1_1"
        self.check("dependency")

    def test_duplicate(self):
        self.turns[1]["update"]["execute"] = ["r1"]
        self.check("dependency")

    def test_no_stop(self):
        self.turns.pop()
        self.check("omission")

    def test_early_stop(self):
        self.turns[1]["update"]["execute"] = []
        self.turns[1]["tool_calls"] = []
        self.check("omission")

    def test_different_dependency(self):
        self.turns[2]["tool_calls"][0]["arguments"]["right"] = 1
        self.check("dependency")

    def test_unobserved_argument(self):
        self.turns[0]["tool_calls"][0]["arguments"]["names"] = ["다른 회사"]
        self.check("arguments")

    def test_corrupt_or_truncated(self):
        for raw, end in [
            ([], True),
            ([""], True),
            (["{}"], True),
            ([compact(self.turns[0])], False),
            (['{"steps":[]}'], True),
            (['{"plan":[],"plan":[]}'], True),
        ]:
            self.assertFalse(grade(self.row, raw, end, CFG["reward"])["passed"])

    def test_independent_rollouts_and_credit(self):
        # One sibling emits an invalid call. Only the other receives the observation.
        class FakeTokenizer:
            def apply_chat_template(self, h, **kwargs):
                return compact(h)

            def __call__(self, text, **kwargs):
                return {"input_ids": [len(json.loads(text))]}

        class MockActor(TrajectoryActor):
            def _generate(actor, uid, prefixes, seeds):
                count = (prefixes[0][0] - 2) // 2
                out = []
                for i, p in enumerate(prefixes):
                    raw = "{}" if count == 0 and i == 0 else compact(self.turns[count])
                    out.append({"events": [{"raw": raw, "finished": True}], "turns": [{"prompt": p}]})
                return out

        actor = MockActor(
            SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=1)),
            FakeTokenizer(),
            {"context_tokens": 16384},
        )
        a, b = actor._batch(self.row, [1, 2])
        self.assertEqual(len(response(a)[0]), 1)
        self.assertFalse(score_draw(a, self.row, CFG)["result"]["passed"])
        self.assertTrue(score_draw(b, self.row, CFG)["result"]["passed"])
        self.assertEqual([t["prompt"][0] for t in b["turns"]], [2, 4, 6, 8, 10])
        self.assertTrue(all(e["reward"] > 0 for e in b["events"]))
        self.assertEqual(len(Session(self.row).history), 2)
