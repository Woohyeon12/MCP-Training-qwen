"""Regression tests for route selection, observation boundaries and source isolation."""

import json
import unittest
from unittest.mock import patch

from core.trajectory import teacher
from generation.dataset import freeze
from serving.planner import route_plan
from serving.server import respond
from settings import CONFIG, read
from training.scoring import grade


def options(mode):
    return {"mode": mode, "port": 8000, "planner": "controller", "writer": "author"}


def policy(question, nodes):
    case = freeze(question, nodes)
    return [m["content"] for m in teacher(case) if m["role"] == "assistant"]


class RoutingTest(unittest.TestCase):
    def test_ordinary_conversation_never_opens_store(self):
        q = "회의 효율을 높이는 방법 두 가지만 써 줘."
        for mode in ("steps", "trajectory"):
            with self.subTest(mode=mode):
                drafts = iter(
                    policy(q, [{"op": "answer"}]) if mode == "trajectory" else ['{"route":"answer"}']
                )
                writes = []

                def infer(messages, model, *_, drafts=drafts, writes=writes):
                    if model == "controller":
                        return next(drafts)
                    writes.append(messages)
                    return "안건을 미리 공유하고 결정 사항을 기록하세요."

                with patch(
                    "sources.store.Store.__init__", side_effect=AssertionError("Unexpected data access")
                ):
                    answer = respond(q, options=options(mode), infer=infer)
                self.assertEqual(answer["state"], "answered")
                self.assertEqual(answer["timing"]["source_reads"], 0)
                self.assertEqual([m[-1]["content"] for m in writes], [q])
                self.assertEqual(answer["trace"], [])

    def test_ambiguous_request_waits_without_authoring(self):
        q = "그 회사 실적 알려 줘."
        reason = "조회할 기업명을 알려 주세요."
        for mode in ("steps", "trajectory"):
            drafts = iter(
                policy(q, [{"op": "clarify", "reason": reason}])
                if mode == "trajectory"
                else [json.dumps({"route": "clarify", "reason": reason})]
            )
            value = respond(q, options=options(mode), infer=lambda *_, drafts=drafts: next(drafts))
            self.assertEqual((value["state"], value["note"]), ("needs_input", reason))
            self.assertEqual(value["timing"]["source_reads"], 0)
            self.assertEqual(value["timing"].get("direct_answer_calls", 0), 0)

    def test_no_fallthrough_to_chat_when_search_is_required(self):
        r = respond(
            "최신 특허 3건 찾아줘", options=options("steps"), infer=lambda *_: '{"route":"answer"}'
        )
        self.assertEqual(r["state"], "needs_input")
        self.assertNotIn("direct_answer_calls", r["timing"])

    def test_mixed_routes_and_arbitrary_answer_arguments_are_invalid(self):
        for obj in [
            {"route": "answer", "steps": []},
            {"route": "answer", "text": "x"},
            {"route": "clarify", "reason": " "},
        ]:
            with self.assertRaises(ValueError):
                route_plan(obj)
        r = respond(
            "질문", options=options("steps"), infer=lambda *_: '{"steps":[{"op":"answer","term":"x"}]}'
        )
        self.assertEqual(r["state"], "needs_input")

    def test_false_route_is_not_rewarded(self):
        answer = policy("글쓰기", [{"op": "answer"}])
        target = freeze("대상 미지정", [{"op": "clarify", "reason": "어느 기업인가요?"}])
        self.assertFalse(grade(target, answer, True, read(CONFIG)["reward"])["passed"])

    def test_lookup_then_calculation_reuses_the_same_read(self):
        q = "연도별 출원 건수 변화"
        nodes = [{"op": "patent_count", "years": [2021, 2022]}, {"op": "compare", "from": 1}]
        fake = {
            "rows": [{"year": 2021, "count": 3}, {"year": 2022, "count": 5}],
            "source": "synthetic",
            "asof": "fixture",
            "years": [2021, 2022],
        }
        with (
            patch("sources.store.Store.__init__", return_value=None),
            patch("sources.store.Store.db", create=True),
            patch("sources.store.Store.__call__", return_value=fake) as source,
        ):
            drafts = iter(policy(q, nodes))
            source.reset_mock()
            turns = []

            def infer(messages, model, *_):
                self.assertEqual(model, "controller")
                turns.append(messages[-1])
                return next(drafts)

            r = respond(q, options=options("trajectory"), infer=infer)
            self.assertEqual(r["state"], "complete", r.get("note"))
            self.assertEqual([s["role"] for s in turns], ["user", "tool", "tool"])
            self.assertEqual(r["timing"]["calculation_count"], 1)
            self.assertEqual(source.call_count, 1)
            self.assertEqual(r["timing"]["source_reads"], 1)
