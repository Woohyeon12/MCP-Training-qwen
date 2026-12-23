"""Exercise compound searches without the model, network, or production data."""

import sqlite3
import unittest

from serving.brief import Brief, content_terms
from serving.constraints import bind_arguments
from serving.context import TurnContext
from serving.planner import check
from serving.scope import Intent
from tools.store import describe_compound_match, news_predicate


class NewsConditions(unittest.TestCase):
    def test_one_document_before_limit(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table docs (title text,body text)")
        db.executemany(
            "insert into docs values (?,?)",
            [
                ("가상운송", "다른 보도"),
                ("다른 기업", "rail"),
                ("가상운송", "RAIL 기술 투자"),
                ("가상운송 신사업", "trailer 공개"),
                ("가상운송 수주", "rail 공급"),
            ],
        )

        def find(**kw):
            clauses, args = news_predicate(
                ["title", "body"], {"term": "가상운송", "also": ["rail"], **kw}
            )
            return [
                r[0] for r in db.execute("select rowid from docs where " + " AND ".join(clauses), args)
            ]

        self.assertEqual(find(), [3, 5])
        self.assertEqual(find(logic="or"), [1, 2, 3, 4, 5])
        self.assertEqual(find(exclude=["수주"]), [3])

    def test_distant_hits_preserve_evidence(self):
        row = {
            "title": "다른 표제",
            "body": "trailer 가상운송은 투자했다. " + "가" * 2200 + " RAIL 운송이 늘었다.",
        }
        describe_compound_match(row, {"term": "가상운송", "also": ["rail"], "field": "all"})
        self.assertIn("가상운송", row["body"])
        self.assertIn("RAIL", row["body"])
        self.assertLessEqual(len(row["body"]), 1800)
        self.assertEqual(row["basis"], "가상운송(본문) · rail(본문)")
        row = {"title": "가상운송", "body": "다른 분야"}
        describe_compound_match(
            row, {"term": "가상운송", "also": ["rail"], "field": "all", "logic": "or"}
        )
        self.assertEqual(row["basis"], "가상운송(제목)")

    def test_multi_term_news_with_compatible_summary(self):
        q = "가상운송 뉴스 중 rail 들어간 보도만 요약해 줘"
        obj = {
            "steps": [
                dict(op="news", term="가상운송", also="rail"),
                {"op": "summarize", "from": 1, "target": "content"},
            ]
        }
        steps = check(q, bind_arguments(Intent(q), obj, None), {})
        self.assertEqual(
            steps[0], dict(op="news", term="가상운송", also=["rail"], logic="and", field="all")
        )
        self.assertEqual(steps[1], {"op": "summary", "from": 1, "target": "articles"})
        obj["steps"][0]["logic"] = "or"
        self.assertEqual(bind_arguments(Intent(q), obj, None)["steps"][0]["logic"], "or")
        obj["steps"][1]["target"] = "unrelated"
        with self.assertRaises(ValueError):
            check(q, bind_arguments(Intent(q), obj, None), {})

    def test_role_count_depends_on_candidates_not_on_subjects(self):
        q = "해상물류 보도 중 항만 내용 요약"
        brief = Brief(("news",), (("해상물류", "해상물류"),), ("항만",), ((),), False, False)

        def one(prompt, n):
            self.assertIn("정확히 1개", prompt[0]["content"])
            return '{"roles":["filter"]}'

        self.assertEqual(content_terms(brief, q, one, {"router_calls": 0}), brief)
        for invalid in ('{"roles":["filter","output"]}', "broken"):
            timing = {"router_calls": 0}
            self.assertIsNone(content_terms(brief, q, lambda *_: invalid, timing))
            self.assertIn("plan_retry", timing)

    def test_unrelated_filters_are_not_carried_over(self):
        ctx = TurnContext([dict(user="과거 주제 rail")], ("sample", "base"))
        for key in ("also", "exclude"):
            with self.assertRaises(ValueError):
                ctx.resolve(
                    dict(route="new", steps=[dict(op="news", term="원예", **{key: ["rail"]})]),
                    "원예 뉴스",
                )
        q = ctx.resolve(
            dict(route="query", turn=1, steps=[dict(op="news", term="원예", also=["rail"])]),
            "같은 조건에 원예 추가",
        )
        self.assertIn("rail", q.question)
