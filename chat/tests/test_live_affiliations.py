"""Regression tests for multi-source requests without a model, GPU or private records."""

import json
import sqlite3
import unittest

from chat.tests.planner_fixture import plan
from core.schema import decode, validate
from serving.engine import run
from tools.affiliations import labels, resolve
from tools.store import Store


class AffiliationNews(unittest.TestCase):
    def setUp(self):
        s = Store.__new__(Store)
        s.db = sqlite3.connect(":memory:")
        s.db.row_factory = sqlite3.Row
        self.addCleanup(s.db.close)
        s.sources = {"corpus": "test", "news": "test", "papers": "test"}
        s.ranges = {"papers": [1990, 2026], "news": ["2020-01-01", "2026-06-30"]}
        s.meta = {"release": "demo"}
        s.db.executescript("""
            CREATE TABLE papers(cn TEXT PRIMARY KEY,year,title,keyword,abstract,affiliation,citations,origin);
            CREATE TABLE companies(code TEXT,company TEXT);
            CREATE TABLE aliases(term TEXT,code TEXT);
            CREATE TABLE news(uid,date,title,media,url,body,origin);
            INSERT INTO companies VALUES ('100001','가온전자'),('100002','가온');
            INSERT INTO aliases VALUES ('가온전자','100001'),('가온','100002');
            INSERT INTO news VALUES
              ('A','2025-02-03','가온전자 신제품 소개','press','url1','기사',NULL),
              ('B','2025-03-04','홍나무, 생산 시작','press','url2','기사',NULL),
              ('C','2025-04-04','가온전자서비스 출시','press','url3','기사',NULL);
        """)

        def insert(i, year, orgs):
            s.db.execute(
                "INSERT INTO papers VALUES (?,?,?,?,?,?,?,?)",
                (f"P{i:04d}", year, "레이저", None, "...", repr(orgs), 0, "test"),
            )

        for n in range(15):
            insert(n, 2025, ["예시대학", "예시대학"])
        insert(20, 2023, ["㈜가온전자 기술연구소", "가온전자(주)", "(주)나무", "(주)나무"])
        insert(21, 2019, ["가온전자"])
        self.store = s
        self.ranking = {"op": "paper_companies", "term": "레이저", "recent_years": 5, "field": "topic"}
        self.ranked = [self.ranking, {"op": "rank", "from": 1, "key": "count", "k": 1}]
        self.workflow = self.ranked + [{"op": "news", "from": 2}]

    def test_aggregates_before_page_and_keeps_ties(self):
        result = self.store("paper_companies", {k: v for k, v in self.ranking.items() if k != "op"})
        self.assertEqual(result["years"], [2021, 2025])
        self.assertEqual(result["affiliation_stats"]["scanned"], 16)
        self.assertEqual(result["affiliation_stats"]["linked"], 1)
        self.assertEqual(
            [(r["company"], r["count"]) for r in result["rows"]], [("가온전자", 1), ("나무", 1)]
        )
        self.assertEqual(result["rows"][0]["code"], "100001")
        self.assertIsNone(result["rows"][1]["code"])
        self.assertEqual(self.store("paper_companies", dict(term="레이저"))["rows"][0]["count"], 2)

    def test_tied_news_requests_and_company_boundaries(self):
        answer, output = run(self.workflow, self.store)
        self.assertEqual(answer["state"], "complete")
        self.assertEqual([t["args"]["term"] for t in answer["trace"]], ["레이저", "가온전자", "나무"])
        self.assertEqual([r["uid"] for r in output["rows"]], ["A"])
        self.assertIn("공동 1위", answer["blocks"][0]["value"])
        self.assertIn("나무 · 일치 기사 없음", answer["blocks"][0]["value"])
        self.assertEqual(answer["executionPlan"]["nodes"][-1]["after"], [2])

    def test_title_priority_body_only_and_repeated_headlines(self):
        db = self.store.db
        db.executemany(
            "INSERT INTO news VALUES (?,?,?,?,?,?,?)",
            [
                (
                    "D",
                    "2026-01-02",
                    "산업 보고서",
                    "one",
                    "url4",
                    "가온전자는 공동연구에 참여했다",
                    None,
                ),
                ("E", "2026-01-02", "산업 보고서", "two", "url5", "가온전자도 참여했다", None),
                ("F", "2026-01-03", "단신", "three", "url6", "홍나무 실적", None),
            ],
        )
        found = self.store("news", dict(term="가온전자", entity="company", field="all"))
        self.assertEqual(found["company_matches"], {"제목": 1, "본문 언급": 2})
        self.assertEqual([r["basis"] for r in found["rows"]], ["제목", "본문 언급"])
        self.assertIn("가온전자", found["rows"][1]["mention"])
        self.assertFalse(self.store("news", dict(term="나무", entity="company", field="all"))["rows"])

    def test_no_result_does_not_replace_company_or_erase_other_results(self):
        self.store.db.execute("DELETE FROM news")
        answer, _ = run(self.workflow, self.store)
        self.assertEqual(answer["state"], "partial")
        self.assertEqual(len(answer["trace"]), 3)
        self.assertIn("일치 기사 없음", answer["blocks"][0]["value"])
        self.store.db.execute("DELETE FROM papers WHERE cn IN ('P0020','P0021')")
        answer, _ = run(self.workflow, self.store)
        self.assertEqual(answer["state"], "partial")
        self.assertEqual(len(answer["trace"]), 1)

    def test_no_guessing_from_text_or_unknown_affiliations(self):
        self.assertEqual(labels("['미완성'"), [])
        self.assertEqual(labels("['연구소','연구소']"), ["연구소"])
        self.assertIsNone(resolve("미상", {}))
        self.assertIsNone(resolve("기업", {"기업": {("1", "기업"), ("2", "기업")}}))
        self.assertIsNone(resolve("가온 대학", {"가온": {("1", "가온")}}))
        self.assertIsNone(resolve("기업연구원", {"기업": {("1", "기업")}}))

    def test_repair_only_model_output(self):
        q = "최신 논문 중 레이저에 관한 논문을 가장 많이 쓴 회사의 뉴스"
        page = dict(op="papers", term="레이저", field="all")
        missing = [page, {"op": "summary", "from": 1, "target": "papers"}]
        bad_count = [
            page,
            {"op": "stats", "from": 1, "by": "affiliation"},
            {"op": "rank", "from": 2, "key": "count", "k": 1},
            {"op": "news", "term": "company_name_from_step_2"},
        ]
        expected = {"steps": self.workflow}
        for raw in [missing, bad_count]:
            self.assertEqual(plan(q, expected, rejected={"steps": raw}), self.workflow)
        self.assertEqual(plan(q, expected), self.workflow)
        with self.assertRaises(ValueError):
            decode(json.dumps(dict(steps=bad_count)))
        self.assertEqual(plan("레이저 관련 논문 요약", {"steps": missing}), missing)
        with self.assertRaises(ValueError):
            plan(q, {"steps": [dict(op="papers", term="임의의단어")]})
        with self.assertRaises(ValueError):
            validate({"steps": [dict(op="news", term="company_name_from_step_2")]})

    def test_user_constraints_and_date_separation(self):
        q = "2019~2023년 레이저 논문 최다 기업의 2025년 뉴스 2건"
        unlinked = [dict(op="papers", term="레이저"), dict(op="news", term="company", limit=2)]
        ranking = dict(op="paper_companies", term="레이저", field="topic")
        steps = plan(
            q,
            {
                "steps": [
                    dict(ranking, years=[2019, 2023]),
                    self.ranked[1],
                    dict(self.workflow[-1], years=[2025, 2025], limit=2),
                ]
            },
            rejected={"steps": unlinked},
        )
        self.assertEqual(steps[0]["years"], [2019, 2023])
        self.assertEqual(steps[-1], {"op": "news", "from": 2, "limit": 2, "years": [2025, 2025]})
        latest = plan(
            "최신 20편의 레이저 논문 최다 회사 뉴스",
            {"steps": [dict(ranking, latest=20), *self.workflow[1:]]},
            rejected={"steps": self.workflow},
        )
        self.assertEqual(latest[0]["latest"], 20)
        self.assertNotIn("recent_years", latest[0])
        with self.assertRaises(ValueError):
            validate({"steps": [dict(self.ranking, years=[2023, 2024])]})
        with self.assertRaises(ValueError):
            validate({"steps": [dict(self.ranking, recent_years=True)]})

    def test_missing_and_copied_news_periods_trigger_replanning(self):
        ranking = dict(op="paper_companies", term="레이저", field="topic", years=[2019, 2023])
        prefix = [ranking, self.ranked[1]]
        news = self.workflow[-1]
        for phrase, years in [
            ("2025년 뉴스", [2025, 2025]),
            ("2024년부터 2025년까지 기사", [2024, 2025]),
            ("뉴스는 2024~2025년", [2024, 2025]),
        ]:
            q = "2019~2023년 레이저 논문 최다 기업의 " + phrase
            expected = [*prefix, dict(news, years=years)]
            for wrong in [news, dict(news, years=ranking["years"])]:
                with self.subTest(phrase=phrase, wrong=wrong):
                    rejected = {"steps": [*prefix, wrong]}
                    self.assertEqual(plan(q, {"steps": expected}, rejected=rejected), expected)


if __name__ == "__main__":
    unittest.main()
