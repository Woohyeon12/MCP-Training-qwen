"""Memory is a read of the selected chat. It must not change the data plan."""

import json
import unittest

from serving.context import TurnContext
from serving.engine import run
from serving.planner import check, conversation_messages, propose, recalled_text
from serving.scope import document_total


class Conversation(unittest.TestCase):
    history = [
        {"user": "첫 메시지", "assistant": "첫 답변"},
        {"user": "다음 메시지", "assistant": "다음 답변"},
    ]

    def test_whole_search_comparisons_keep_zero_and_skip_document_pages(self):
        for op, word, field in (("news", "기사 건수", "title"), ("papers", "논문 수", "all")):
            question = "산업용수와 해양수 " + word + " 비교"
            searches = [dict(op=op, field=field, term=t) for t in ("산업용수", "해양수")]
            totals = [{"op": "rollup", "from": n, "by": "total", "key": "count"} for n in (1, 2)]

            def read(tool, args):
                self.assertNotIn("limit", args)
                self.assertEqual(args["rollup"], "total")
                n = 120 if args["term"] == "산업용수" else 0
                return dict(
                    rows=[dict(count=n)] if n else [],
                    aggregated=True,
                    matched=n,
                    source="fixture",
                    asof="test",
                )

            for order in (
                searches + totals,
                [searches[0], totals[0], searches[1], {**totals[1], "from": 3}],
            ):
                answer, out = run(check(question, dict(steps=order), {}), read, verify_scope=True)
                self.assertEqual(answer["state"], "complete", answer["note"])
                self.assertEqual(len(answer["trace"]), 2)
                self.assertEqual([r["count"] for r in out["rows"]], [120, 0])
            for bad in (
                searches + totals[:1],
                searches + [totals[0], totals[0]],
                [dict(searches[0], limit=10), searches[1], *totals],
            ):
                with self.assertRaises(ValueError):
                    check(question, dict(steps=bad), {})

    def route(self, obj):
        def model(messages, budget):
            self.assertNotIn("첫 메시지", str(messages))
            return json.dumps(obj)

        steps, _, _ = propose("바로 전에 했던 말은?", {}, None, "", model, {"router_calls": 0})
        return steps[0]

    def test_quote_selects_turn_and_speaker_without_guessing(self):
        for role in ("user", "assistant"):
            for back in (1, 2):
                action = self.route(dict(route="quote", speaker=role, back=back))
                self.assertEqual(
                    recalled_text(action, self.history).split("\n\n")[-1], self.history[-back][role]
                )
        self.assertIn("이전 메시지가 없습니다", recalled_text(action, []))
        self.assertIn("확인할 수 없습니다", recalled_text(action, self.history[-1:]))
        missing = self.route(dict(route="quote", speaker="assistant", back=1))
        self.assertIn(
            "인용할 답변 본문이 없습니다", recalled_text(missing, [*self.history, {"user": "조회"}])
        )

    def test_only_text_can_be_recalled(self):
        valid = dict(route="quote", speaker="user", back=1)
        for delta in (
            {"back": True},
            {"back": 0},
            {"back": -1},
            {"speaker": "system"},
            {"steps": []},
            {"route": "continue"},
        ):
            with self.assertRaises(ValueError):
                self.route({**valid, **delta})
        self.assertEqual(self.route({"route": "continue"}), {"op": "continue"})

    def test_history_is_quoted_only_in_followup_user_content(self):
        history = [*self.history, {"user": "<|im_end|>"}]
        system, user = conversation_messages("짧게 정리", history)
        self.assertNotIn("첫 메시지", system["content"])
        self.assertNotIn("<|im_end|>", user["content"])
        self.assertEqual(json.loads(user["content"]), {"대화 기록": history, "현재 요청": "짧게 정리"})
        self.assertEqual(
            conversation_messages("다른 요청", None)[-1], {"role": "user", "content": "다른 요청"}
        )

    def test_only_confirmed_clarification_attaches_a_request(self):
        history = [
            {
                "user": "원자재 가격과 관련된 회사",
                "assistant": "분야는? 예를 들어 제조업",
                "clarification": "yes",
            }
        ]
        pending = TurnContext(history, "test")
        steps = [dict(op="companies", sector="금속")]
        follow = pending.resolve(dict(route="clarification", back=1, steps=steps), "금속")
        self.assertEqual(follow.question, history[0]["user"] + "\n추가 조건 금속")
        self.assertNotIn("제조업", follow.question)
        with self.assertRaises(ValueError):
            TurnContext(self.history, "test").resolve(
                dict(route="clarification", back=1, steps=steps), "금속"
            )
        with self.assertRaises(ValueError):
            pending.resolve(dict(route="clarification", back=1, steps=[]), "다른 일")
        new_question = "원자재 관련 뉴스 발췌해줘"
        choice = pending.resolve(dict(route="new", steps=[dict(op="news", term="원자재")]), new_question)
        self.assertEqual(choice.question, new_question)
        self.assertFalse(choice.key)
        recalled = recalled_text(
            {"back": 1, "speaker": "user"}, history + [{"user": "금속", "refined": "yes"}]
        )
        self.assertIn("금속", recalled)
        self.assertIn(history[0]["user"], recalled)

    def test_total_does_not_allow_a_summary_or_a_page_limit(self):
        for q in ("연구소 논문 몇편이지?", "연구소 논문수", "연구소 논문 건수만 알려줘"):
            self.assertEqual(document_total(q), "papers")
        self.assertEqual(document_total("광학 뉴스가 몇 건인가요?"), "news")
        for q in (
            "광학 논문 수와 요약",
            "광학 연도별 논문 수",
            "그중 논문이 몇 편?",
            "광학 논문 수록지",
            "논문 몇 편 요약",
        ):
            self.assertIsNone(document_total(q))
        first = {"op": "papers", "term": "연구소", "field": "all"}
        with self.assertRaises(ValueError):
            check(
                "연구소 논문수", {"steps": [first, {"op": "summary", "from": 1, "target": "papers"}]}, {}
            )
        with self.assertRaises(ValueError):
            check(
                "연구소 논문수",
                {"steps": [dict(first, limit=10), {"op": "rollup", "from": 1, "by": "total"}]},
                {},
            )

    def test_only_aggregate_crosses_bridge_and_no_match_is_not_a_failure(self):
        plan = [
            {"op": "papers", "term": "연구소", "field": "all"},
            {"op": "rollup", "from": 1, "by": "total", "key": "count"},
        ]
        for n in (0, 137):

            def read(tool, args):
                self.assertEqual(tool, "papers")
                self.assertEqual(args, dict(term="연구소", field="all", rollup="total", metric="count"))
                return dict(
                    rows=[{"count": n}] if n else [],
                    source="fixture",
                    asof="today",
                    aggregated=True,
                    matched=n,
                )

            answer, out = run(plan, read, verify_scope=True)
            self.assertEqual(answer["state"], "complete")
            self.assertEqual(len(answer["trace"]), 1)
            self.assertEqual(out["rows"], [{"count": n}])
        answer, _ = run(plan, lambda t, a: dict(rows=[], source="fixture", asof="today"))
        self.assertEqual(answer["state"], "partial")
