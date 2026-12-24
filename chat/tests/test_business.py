"""Company and document regressions with synthetic inputs."""

import sqlite3
import unittest

from chat.tests.planner_fixture import plan
from core.operations import BUSINESS
from core.schema import FIELDS, validate
from serving.cache import REPORTS
from serving.context import TurnContext
from serving.engine import run
from serving.metrics import LINKS
from serving.planner import check as check_plan
from serving.verify import verify_answer
from tools import business
from tools.store import check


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
        steps = [dict(op="business", names=["다른기업"], metrics=["sales"])]
        with self.assertRaises(ValueError):
            check_plan("가상기업의 매출", dict(steps=steps), {})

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
        question = "2021년 가공 업종의 연구개발비 상위 3곳과 직원 수"
        source = dict(op="business", years=[2021, 2021], metrics=["rnd", "employees"])
        sector = dict(source, sector="가공")
        rank = {"op": "rank", "from": 1, "key": "rnd", "k": 3}
        steps = [sector, rank]
        split = [dict(sector, metrics=[m]) for m in source["metrics"]]
        split.append({**rank, "from": 2})
        self.assertEqual(plan(question, dict(steps=steps), rejected=dict(steps=split)), steps)
        for invalid in ([dict(source, names=["가공"]), rank], [sector, dict(rank, k=5)]):
            with self.subTest(steps=invalid), self.assertRaises(ValueError):
                check_plan(question, dict(steps=invalid), {})

    def test_followup_uses_only_selected_rows(self):
        row = dict(size_code="2", year=2021, code="100000", company="자료회사")
        previous = {"rows": [row], "sources": [], "result_complete": True}
        key = REPORTS.put("test", dict(tool="business", arguments={}, output=previous))
        turns = TurnContext([], "test", selected=key)

        def read(op, args):
            self.assertEqual(op, "business_documents")
            self.assertEqual(args, dict(kind=domain, codes=["100000"], years=[2021, 2021], limit=2))
            return dict(rows=[dict(row, title=f"예시 {n}") for n in (1, 2)], source="test", asof="2021")

        for text, domain in (
            ("그 회사의 해당 연도 뉴스 제목 2건을 보여줘", "news"),
            ("해당 기업의 그해 특허 제목 2건을 보여줘", "patents"),
            ("같은 기업 논문 2편 제목을 알려줘", "papers"),
        ):
            steps = [{"op": "previous"}, {"op": domain, "from": 1, "limit": 2}]
            choice = turns.resolve(dict(route="table", turn=0, steps=steps), text)
            checked = check_plan(text, dict(steps=steps), {}, choice.table)
            _, output = run(checked, read, choice.table)
            self.assertTrue(output["result_complete"])
            self.assertEqual([item["title"] for item in output["rows"]], ["예시 1", "예시 2"])

        titles = [dict(op="previous"), {"op": "news", "from": 1, "limit": 2}]
        with self.assertRaises(ValueError):
            turns.resolve(dict(route="new", steps=titles), "새기업 뉴스 제목 2건")
        self.assertIsNone(turns.choice)
        with self.assertRaises(ValueError):
            check_plan("그 회사의 뉴스 요약", dict(steps=titles), {}, previous)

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
        question = "2022년 가상기업 직원 수와 논문 제목"
        source = dict(
            op="business", names=["가상기업"], years=[2022, 2022], metrics=["employees", "paper_total"]
        )
        papers = {"op": "papers", "from": 1, "limit": 1}
        news = dict(papers, op="news")
        steps = [source, papers]
        wrong_year = [dict(source, years=["2018", "2018"]), papers]
        self.assertEqual(plan(question, dict(steps=steps), rejected=dict(steps=wrong_year)), steps)
        with self.assertRaises(ValueError):
            check_plan(question, dict(steps=[source, news]), {})
        self.assertEqual(news["op"], "news")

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
        source = dict(op="business", sector="테스트", years=[2021, 2021], metrics=["tech_staff", *LINKS])
        rank = {"op": "rank", "from": 1, "key": "tech_staff", "k": 2}
        for missing in LINKS:
            incomplete = dict(source, metrics=[m for m in source["metrics"] if m != missing])
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                check_plan(question, dict(steps=[incomplete, rank]), {})
        steps = check_plan(question, dict(steps=[source, rank]), {})

        def read(op, args):
            self.assertEqual(op, "business")
            self.assertEqual(args["years"], [2021, 2021])
            self.assertTrue(set(LINKS) <= set(args["metrics"]))
            return dict(
                rows=[
                    dict(
                        tech_staff=staff,
                        size_code="0",
                        company=str(i),
                        patent_total=i,
                        news_total=i + 10,
                        paper_total=i + 20,
                    )
                    for i, staff in enumerate([4, 1, 9, None])
                ],
                source="test",
                asof="2021",
                missing={"tech_staff": 1},
                business_notes=[],
            )

        a, out = run(steps, read)
        verify_answer(question, steps, a, out)
        self.assertEqual([r["tech_staff"] for r in out["rows"]], [9, 4])
        totals = [(r["patent_total"], r["news_total"], r["paper_total"]) for r in out["rows"]]
        self.assertEqual(totals, [(2, 12, 22), (0, 10, 20)])
        self.assertTrue(a["validation"]["satisfied"])
