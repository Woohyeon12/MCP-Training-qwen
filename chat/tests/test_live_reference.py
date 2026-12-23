"""Only verified result rows can supply metadata for conversational follow-ups."""

import json
import unittest

from serving.engine import table
from serving.planner import propose
from serving.reference import (
    cited_table,
    field_step,
    paper_citations,
    schema,
    show_fields,
    validate_reference,
)
from tools.store import check


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(cn="C1", title="색인 첫째", affiliation="", citations=0, year=2024),
            dict(cn="C2", title="제외한 문서", affiliation="이전 기관", citations=77, year=2024),
            dict(
                cn="C3",
                title="색인 셋째",
                affiliation="['소속 A','소속 A','소속 B']",
                citations=5,
                year=2023,
            ),
        ]
        self.before = dict(
            rows=self.rows, selection={"name": "papers", "args": {"term": "새 질문에 노출 금지"}}
        )
        self.ref = {"listed": ["C1", "C2", "C3"], "cited": ["C3", "C1"]}
        self.view = schema(self.before, self.ref)
        self.fields = {"route": "fields", "fields": ["author"]}

    def test_citation_order_not_result_order_and_no_fabricated_author(self):
        paper_citations(
            {"blocks": [table("근거", [dict(cn="C3", excerpt="a"), dict(cn="C1", excerpt="b")])]},
            self.before,
        )
        ref = {**self.ref, "cited": ["C2"]}
        m = {}
        result = show_fields(field_step(self.fields, self.view), self.before, ref, None, table, m)
        self.assertEqual(m["mcp_calls"], 0)
        self.assertEqual(result["state"], "partial")
        self.assertEqual(
            result["blocks"][0]["rows"],
            [
                ["[1]", "색인 셋째", "C3", "미수록", "소속 A · 소속 B"],
                ["[2]", "색인 첫째", "C1", "미수록", "소속 미기재"],
            ],
        )
        self.assertEqual(cited_table(self.before, ref)["rows"], [self.rows[2], self.rows[0]])

    def test_verified_local_id_recovery_after_server_restart(self):
        calls = []

        def read(name, args):
            calls.append((name, args))
            return dict(rows=self.rows[::-1], source="PC 로컬")

        step = field_step(dict(self.fields, positions=[2], fields=["year", "citations"]), self.view)
        result = show_fields(step, None, self.ref, read, table, {})
        self.assertEqual(calls, [("paper_details", {"ids": ["C3", "C1"]})])
        self.assertEqual(result["blocks"][0]["rows"], [["[2]", "색인 첫째", "C1", 2024, 0]])
        with self.assertRaises(ValueError):
            show_fields(step, None, self.ref, lambda *_: dict(rows=[], source="PC"), table, {})

    def test_explicit_list_and_invalid_selection(self):
        step = field_step(dict(self.fields, scope="listed"), self.view)
        self.assertEqual(
            len(show_fields(step, self.before, self.ref, None, table, {})["blocks"][0]["rows"]), 3
        )
        for opts in (
            dict(positions=[0]),
            dict(positions=[True]),
            dict(positions=[3]),
            dict(fields=["bad"]),
            dict(steps=[]),
            dict(scope="all"),
        ):
            with self.assertRaises(ValueError):
                field_step(dict(self.fields, **opts), self.view)
        for invalid in [["x;"], [3], [], ["A"] * 101]:
            with self.assertRaises(ValueError):
                validate_reference(dict(listed=invalid))
            with self.assertRaises(ValueError):
                check("paper_details", {"ids": invalid})

    def test_repetition_is_not_a_row_number(self):
        step = field_step(self.fields, self.view, "한 번 더 소속을 보여줘")
        self.assertNotIn("positions", step)
        for q in ("두 번째 소속은?", "2번 논문 소속은?"):
            with self.assertRaises(ValueError):
                field_step(self.fields, self.view, q)
            self.assertEqual(
                field_step(dict(self.fields, positions=[2]), self.view, q)["positions"], [2]
            )
        count = field_step(dict(self.fields, fields=["count"]), self.view, "몇 편인데?")
        self.assertIn(
            "2편", show_fields(count, self.before, self.ref, None, table, {})["blocks"][0]["value"]
        )

    def test_router_can_choose_a_digest_but_cannot_override_missing_or_filtered_data(self):
        def model(messages, _):
            self.assertIn('"route":"digest"', messages[0]["content"])
            self.assertNotIn("소속 A", str(messages))
            return '{"route":"digest"}'

        steps = propose(
            "이 중 눈여겨볼 대목이 뭐야?",
            {},
            None,
            "",
            model,
            {"router_calls": 0},
            candidate=self.before,
        )[0]
        self.assertEqual(steps, [dict(op="digest")])

        def as_report(messages, _):
            self.assertIn('"route":"report"', messages[0]["content"])
            return '{"route":"report"}'

        steps = propose(
            "이걸 보고용 문서로 작성해줘",
            {},
            None,
            "",
            as_report,
            {"router_calls": 0},
            candidate=self.before,
        )[0]
        self.assertEqual(steps, [dict(op="report")])
        with self.assertRaises(ValueError):
            propose(
                "최근 3편으로 보고서 작성",
                {},
                None,
                "",
                lambda *_: '{"route":"report"}',
                {"router_calls": 0},
                candidate=self.before,
            )
        for q, candidate in [
            ("핵심 대목은?", None),
            ("최근 3편 요약", self.before),
            ("2023년만 요약", self.before),
        ]:
            with self.assertRaises(ValueError):
                propose(
                    q,
                    {},
                    None,
                    "",
                    lambda *_: '{"route":"digest"}',
                    {"router_calls": 0},
                    candidate=candidate,
                )

    def test_model_receives_only_schema_unless_explicitly_selected(self):
        def choose(messages, n):
            self.assertNotIn("새 질문에 노출 금지", str(messages))
            self.assertNotIn("소속 A", str(messages))
            self.assertIn("affiliation", str(messages))
            return json.dumps(self.fields)

        step = propose(
            "어디에서 썼지?",
            {},
            None,
            "",
            choose,
            {"router_calls": 0},
            candidate=self.before,
            reference=self.ref,
        )[0][0]
        self.assertEqual(step["scope"], "cited")
        with self.assertRaises(ValueError):
            propose(
                "어디에서 썼지?", {}, None, "", lambda *_: json.dumps(self.fields), {"router_calls": 0}
            )
        with self.assertRaises(ValueError):
            propose(
                "그중 가장 높은 피인용 수",
                {},
                None,
                "",
                choose,
                {"router_calls": 0},
                candidate=self.before,
                reference=self.ref,
            )
        plan = [dict(op="news", term="다른 주제", limit=3)]
        new = propose(
            "다른 주제 뉴스 3건",
            {},
            None,
            "",
            lambda *_: json.dumps(dict(steps=plan)),
            {"router_calls": 0},
            candidate=self.before,
            reference=self.ref,
        )[0]
        self.assertEqual(plan, new)
