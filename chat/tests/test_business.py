"""Company and document regressions with synthetic inputs."""

import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sources"), str(ROOT / "remote")]
import business
import live_business
from live_engine import run
from live_ops import BUSINESS
from live_plan import FIELDS, validate
from live_verify import validate_plan, verify_answer
from local_data import check


class Rules(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(set(BUSINESS), business.METRICS)
        self.assertIn("business", FIELDS)
        self.assertIn("rollup", FIELDS)
        for args in (
            dict(metrics=["business_number"], names=["법인"]),
            dict(metrics=["size"], names=[]),
            dict(metrics=["sales"], size="대기업", sql="x"),
            dict(names=["회사"], metrics=["sales", "sales"]),
            dict(names=["회사"], codes=["123456"], metrics=["rnd"]),
            dict(size="2", metrics=["size"]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                check("business", args)
        for metrics in ([], ["business_number"], ["corp_code"], ["sales", "sales"], [1]):
            with self.assertRaises(ValueError):
                validate({"steps": [dict(op="business", names=["a"], metrics=metrics)]})

    def test_sources_cannot_reassign_company(self):
        with self.assertRaises(ValueError):
            live_business.plan(
                "가상기업의 매출", [dict(op="business", names=["다른기업"], metrics=["sales"])], None
            )

    def test_technical_staff_integrity(self):
        r = business.technical(
            {"total_employees": "20", "total_technical_staff": "21", "new_technology_certification": "3"}
        )
        self.assertIsNone(r["tech_ratio"])
        self.assertIsNone(r["tech_staff"])
        self.assertEqual(r["new_tech"], 3)
        self.assertEqual(
            business.technical({"total_employees": "30", "total_technical_staff": "3"})["tech_ratio"], 10
        )

    def test_sector_and_repeated_projections(self):
        raw = [dict(op="business", names=["가공"], metrics=[m]) for m in ("rnd", "employees")]
        raw.append({"op": "rank", "from": 2, "key": "rnd", "k": 5})
        steps = live_business.plan("2021년 가공 업종의 연구개발비 상위 3곳과 직원 수", raw, None)
        self.assertEqual(steps[0]["sector"], "가공")
        self.assertNotIn("names", steps[0])
        self.assertEqual(steps[0]["metrics"], ["rnd", "employees"])
        self.assertEqual(steps[1]["from"], 1)
        self.assertEqual(steps[1]["k"], 3)

    def test_followup_uses_only_selected_rows(self):
        previous = {"rows": [dict(size_code="2", year=2021, code="100000", company="자료회사")]}
        for text, domain in (
            ("그 회사의 해당 연도 뉴스 제목 2건을 보여줘", "news"),
            ("해당 기업의 그해 특허 제목 2건을 보여줘", "patents"),
            ("같은 기업 논문 2편 제목을 알려줘", "papers"),
        ):
            self.assertEqual(
                live_business.followup(text, previous),
                [{"op": "previous"}, {"op": domain, "from": 1, "limit": 2}],
            )
        self.assertIsNone(live_business.followup("새기업 뉴스 제목 2건", previous))
        self.assertIsNone(live_business.followup("그 회사의 뉴스 요약", previous))

    def test_unknown_unit_never_ranked(self):
        audit = object.__new__(business.MoneyChecks)
        audit.groups = set()
        audit.samples = {}
        r = audit.project(
            dict(
                id="sample",
                unit="",
                base_year="2021",
                sales_base="2000",
                operating_profit_base="600",
                rnd_expenses_base="34",
            ),
            {"sales", "margin", "rnd"},
        )
        self.assertEqual(r["raw_sales"], "2,000")
        self.assertNotIn("sales", r)
        self.assertIsNone(r["margin"])
        self.assertEqual(r["rnd"], 34)

    def test_single_year_and_correct_document(self):
        raw = [
            dict(op="business", names=["가상기업"], years=["2018", "2018"], metrics=["employees"]),
            {"op": "news", "from": 1, "limit": 1},
        ]
        plan = live_business.plan("2022년 가상기업 직원 수와 논문 제목", raw, None)
        self.assertEqual(plan[0]["years"], [2022, 2022])
        self.assertIn("paper_total", plan[0]["metrics"])
        self.assertEqual(plan[-1]["op"], "papers")
        self.assertEqual(raw[-1]["op"], "news")

    def test_join_requires_valid_pair_and_year(self):
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.executescript("""ATTACH ':memory:' AS biz;
                CREATE TABLE biz.company_info(stock_code,business_number);
                CREATE TABLE biz.company_finance(stock_code,business_number,base_year);
                INSERT INTO biz.company_info VALUES ('100000','0123456789'),('200000','');
                INSERT INTO biz.company_finance VALUES ('100000','0123456789','2022'),('200000','','2022'),
                 ('100000','0000000001','2022'),('100000','0123456789','22');""")
            b = object.__new__(business.Business)
            b.db = db
            self.assertEqual(
                list(b.records("company_finance", {"100000", "200000"}, [2022, 22])), [("100000", 2022)]
            )

    def test_missing_in_selected_company_does_not_look_complete(self):
        steps = [
            dict(op="business", sector="예시", metrics=["rnd", "patent_total"]),
            {"op": "rank", "from": 1, "key": "rnd", "k": 1},
        ]

        def read(*_):
            return dict(
                rows=[
                    dict(size_code="0", rnd=14, patent_total=None),
                    dict(size_code="2", rnd=10, patent_total=1),
                ],
                source="local",
                asof="2023",
                business_notes=[],
                missing={"patent_total": 1},
            )

        a, out = run(steps, read)
        self.assertEqual(a["state"], "partial")
        self.assertIn("특허 출원", a["note"])
        self.assertEqual(out["rows"][0]["rnd"], 14)

    def test_multiple_source_rank(self):
        question = "2021년 테스트 업종 기술직이 많은 상위 2개 기업의 특허, 뉴스, 논문 수"
        raw = [
            dict(op="business", sector="테스트", metrics=["tech_staff"]),
            {"op": "rank", "from": 1, "key": "tech_staff", "k": 8},
        ]
        steps = live_business.plan(question, raw, None)
        validate_plan(question, steps, None)

        def read(op, args):
            self.assertTrue(set(live_business.LINKS) <= set(args["metrics"]))
            return dict(
                rows=[dict(tech_staff=i, size_code="0", company=str(i)) for i in [4, 1, 9, None]],
                source="test",
                asof="2021",
                missing={"tech_staff": 1},
                business_notes=[],
            )

        a, out = run(steps, read)
        verify_answer(question, steps, a, out)
        self.assertEqual([r["tech_staff"] for r in out["rows"]], [9, 4])
        self.assertTrue(a["validation"]["satisfied"])
