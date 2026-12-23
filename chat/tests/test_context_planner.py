"""Conversation planning contracts, independent of model accuracy or private data."""

import json
import unittest

from serving.cache import REPORTS
from serving.context import TurnContext
from serving.insight import explain_position
from serving.planner import propose
from serving.research import resolve


class ContextPlan(unittest.TestCase):
    def setUp(self):
        self.scope = ("local", "unittest")
        self.rows = [dict(title="untrusted row", year=2023, cn="ID-X", citations=4)]

        def save(name, **values):
            return REPORTS.put(
                self.scope, dict(tool=name, arguments={}, output=dict(result_complete=True, **values))
            )

        self.key = save("table", rows=self.rows)
        self.recap = save(
            "recap",
            question="운송 관련 논문",
            summary="untrusted answer",
            rows=[],
            reportKey=self.key,
            tables=[dict(key=self.key, label="통계", columns=["year"])],
        )
        self.chat = [
            dict(user="운송 관련 논문", recapKey=self.recap, reportKey=self.key),
            dict(user="다른 요청", assistant="어떤 기간?", clarification="yes"),
        ]
        self.context = TurnContext(self.chat, self.scope)

    def test_planner_binds_each_operation_from_model_and_never_receives_cache_keys(self):
        for action in ("report", "digest", "titles", "insight", "explain"):
            calls = []

            def model(prompt, n):
                calls.append(prompt)
                return json.dumps(
                    dict(route=action, back=2, **({"item_index": 2} if action == "explain" else {}))
                )

            timing = {"router_calls": 0}
            steps, _, _ = propose("사용자 요청", {}, None, "", model, timing, turns=self.context)
            self.assertEqual(steps, [dict(op=action)])
            self.assertEqual(len(calls), 1)
            for secret in (self.key, self.recap, "untrusted row", "untrusted answer"):
                self.assertNotIn(secret, str(calls))
            self.assertEqual(self.context.choice.key, self.recap)

    def test_reject_expired_invented_and_mismatched_bindings(self):
        for obj in [
            dict(route="titles", back=1),
            dict(route="fields", back=2, table=2),
            dict(route="explain", back=2, item_index=True),
            dict(route="report", back=-1),
            dict(route="new", steps=[dict(op="previous")]),
            dict(route="report", back=0),
            dict(route="table", back=2, steps=[dict(op="news", term="위조")]),
            dict(route="query", back=2, steps=[dict(op="news", term="위조")]),
            dict(route="clarification", back=2, steps=[dict(op="news", term="운송")]),
            dict(route="titles", back=True),
            dict(route="titles", back=7),
        ]:
            with self.assertRaises(ValueError):
                self.context.resolve(obj, "현재 발화")
        for wrong in (("local", "other"), ("other", "unittest")):
            with self.assertRaises(ValueError):
                TurnContext(self.chat, wrong).resolve(dict(route="digest", back=2), "사용자 요청")

    def test_columns_and_ordinals_are_distinct_from_conversation_positions(self):
        raw = dict(route="fields", fields=["year"], positions=[1], back=2, table=1)
        steps, _, _ = propose(
            "첫 번째", {}, None, "", lambda *_: json.dumps(raw), {"router_calls": 0}, turns=self.context
        )
        self.assertEqual(self.context.choice.back, 2)
        self.assertEqual(self.context.choice.key, self.key)
        self.assertEqual(steps[0]["positions"], [1])
        self.assertEqual(self.context.choice.table["rows"], self.rows)
        raw = dict(route="quote", speaker="user", back=2)
        steps, _, _ = propose(
            "대화", {}, None, "", lambda *_: json.dumps(raw), {"router_calls": 0}, turns=self.context
        )
        self.assertEqual(steps[0]["op"], "recall")
        self.assertFalse(self.context.choice.key)

    def test_invalid_then_valid_plan_can_never_keep_old_selection(self):
        decisions = iter([dict(route="fields", back=2, fields=["bogus"]), dict(route="answer")])

        def model(prompt, n):
            self.assertIn("운송 관련 논문", prompt[-1]["content"])
            return json.dumps(next(decisions))

        metrics = {"router_calls": 0}
        steps, _, _ = propose("안녕하세요", {}, None, "", model, metrics, turns=self.context)
        self.assertEqual(steps, [dict(op="answer")])
        self.assertEqual(metrics["router_calls"], 2)
        self.assertEqual(
            self.context.choice.describe(), dict(required=False, source="none", turn_offset=0)
        )

    def test_chronology_and_rejection_of_cross_topic_terms(self):
        self.assertEqual(self.context.resolve(dict(route="fields", turn=1), "앞서").back, 2)
        self.assertEqual(self.context.resolve(dict(route="quote", turn=2), "방금").back, 1)
        with self.assertRaises(ValueError):
            self.context.resolve(dict(route="new", steps=[dict(op="news", term="운송")]), "새 요청")
        with self.assertRaises(ValueError):
            self.context.resolve(dict(route="fields", turn=3), "대화 범위 초과")
        with self.assertRaises(ValueError):
            self.context.resolve(dict(route="fields", turn=1, back=1), "충돌")
        obj = dict(route="rank", turn=1, key="citations", k=1, order="desc")
        self.context.resolve(obj, "가장 높은 자료")
        self.assertEqual(
            obj["steps"],
            [
                dict(op="previous"),
                {"op": "rank", "key": "citations", "from": 1, "k": 1, "order": "desc"},
            ],
        )

    def test_explicit_selection_condition_refinement_and_query_change(self):
        turns = TurnContext(self.chat, self.scope, self.key)
        choice = turns.resolve(dict(route="titles", back=0), "다시")
        self.assertEqual(choice.key, self.key)
        choice = turns.resolve(
            dict(route="query", back=2, steps=[dict(op="news", term="운송")]), "그 주제 뉴스"
        )
        self.assertIn("운송", choice.question)
        self.assertNotIn("논문", choice.question)
        self.assertFalse(choice.key)
        choice = turns.resolve(
            dict(route="clarification", back=1, steps=[dict(op="paper_count", years=[2022, 2022])]),
            "2022년",
        )
        self.assertIn("다른 요청", choice.question)
        self.assertIn("2022년", choice.question)

    def test_misread_document_number_is_replanned_not_silently_replaced(self):
        for question in ("8번을 쓴 이유", "인용 [8]의 근거"):
            decisions = iter([2, 8])
            metrics = {"router_calls": 0}

            def model(prompt, limit):
                return json.dumps(dict(route="explain", turn=1, item_index=next(decisions)))

            propose(question, {}, None, "", model, metrics, turns=self.context)
            self.assertEqual(metrics["router_calls"], 2)
            self.assertEqual(self.context.choice.item, 8)
            self.assertEqual(self.context.choice.back, 2)
        self.assertEqual(
            self.context.resolve(
                dict(route="explain", turn=1, item_index=4), "2번 전 결과에서 4번 근거"
            ).item,
            4,
        )

    def test_summary_scope_comes_from_the_plan(self):
        for basis, outcome in (("title", "titles"), ("content", "digest")):
            doc = dict(route="summarize", basis=basis, turn=1)
            steps, _, _ = propose(
                "같은 사용자 요청",
                {},
                None,
                "",
                lambda *_: json.dumps(doc),
                {"router_calls": 0},
                turns=self.context,
            )
            self.assertEqual(steps, [dict(op=outcome)])
        for basis in (None, "unknown"):
            with self.assertRaises(ValueError):
                self.context.resolve(dict(route="summarize", basis=basis, turn=1), "가공")

    def test_unary_table_input_is_bound_only_if_unique(self):
        def prepare(*operations):
            plan = dict(route="table", turn=1, steps=[dict(op="previous"), *operations])
            self.context.resolve(plan, "저장된 표 계산")
            return plan["steps"][-1]

        self.assertEqual(prepare(dict(op="rank", key="citations", k=2))["from"], 1)
        self.assertEqual(prepare({"op": "rank", "from": 9})["from"], 9)
        self.assertNotIn("from", prepare(dict(op="filter"), dict(op="rank")))
        self.assertNotIn("from", prepare(dict(op="join")))

    def test_two_abbreviations_require_independent_registry_evidence(self):
        names = ("제일전기", "제일전자", "AB산업유통", "산지유통")
        firms = [
            dict(company=n, code=str(i), sector="전자", business="부품") for i, n in enumerate(names)
        ]
        pairs = [("제전", "제일전기"), ("산유", "불명")]

        def check_name(raw, options, others):
            expected = list(names[:2]) if raw == "제전" else list(names[2:])
            self.assertEqual(options, expected)
            self.assertEqual(others, [n for n in names if n not in expected])
            return expected[-1]

        self.assertEqual([r.name for r in resolve(pairs, firms, check_name)], ["제일전자", "산지유통"])
        with self.assertRaises(ValueError):
            resolve(pairs, firms, lambda *_: None)

    def test_explicit_document_comparison_after_a_different_task(self):
        history = [
            dict(user="제일전자 소식"),
            dict(user="다른 주제", assistant="어떤 기간?", clarification="yes"),
        ]
        context = TurnContext(history, self.scope)
        plan = dict(
            route="research",
            sources=["papers", "patents"],
            terms=[],
            entities=[["제전", "제일전자"], ["산유", "산지유통"]],
        )
        q = "제전 산유 논문과 특허 비교"
        steps, _, _ = propose(
            q, {}, None, "", lambda *_: json.dumps(plan), {"router_calls": 0}, turns=context
        )
        self.assertEqual(steps[0]["brief"].sources, ("papers", "patents"))
        self.assertEqual(context.choice.source, "none")
        for invalid in (dict(plan, sources=["papers"]), dict(plan, entities=[["제일전자", "제일전자"]])):
            with self.assertRaises(ValueError):
                propose(
                    q, {}, None, "", lambda *_: json.dumps(invalid), {"router_calls": 0}, turns=context
                )

    def test_document_id_from_model_not_inferred_from_question(self):
        docs = [dict(group="X", date="2020", title="일"), dict(group="X", date="2020", title="이")]
        self.assertIn("[2] 이", explain_position("뒤의 자료", dict(documents=docs), 2)[0]["value"])
        with self.assertRaises(ValueError):
            explain_position("범위 초과", dict(documents=docs), 3)
