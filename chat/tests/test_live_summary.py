"""Replay planner errors independently of model weights and private query results."""

import json
import sqlite3
import unittest

from chat.tests.planner_fixture import plan as generated
from core.schema import decode, validate
from serving.engine import run
from serving.planner import check as check_proposal
from serving.summary import (
    document_messages,
    document_text,
    partial_articles,
    select_documents,
    summarize_documents,
    summarize_table,
)
from tools.store import Store


def data(rows):
    return dict(rows=rows, source="test", asof="now")


class PaperPlans(unittest.TestCase):
    def test_empty_options_are_not_identifiers(self):
        for marker in (False, True, 0, "", None):
            raw = dict(op="papers", term="소재", cn=marker, years=[], limit=5)
            plan = generated(
                "소재 논문",
                {"steps": [dict(op="papers", term="소재", limit=5)]},
                rejected={"steps": [raw]},
            )
            self.assertEqual(plan, [dict(op="papers", term="소재", limit=5)])
            with self.assertRaises(ValueError):
                decode(json.dumps(dict(steps=[raw])))

    def test_unknown_terms_and_requested_constraints_stay_strict(self):
        for step in (
            dict(term="소재", cn="REAL"),
            dict(cn=False),
            dict(term="소재", field="content"),
            dict(term="소재", years=[2023, 2020]),
            dict(term="소재", years=[]),
        ):
            with self.assertRaises(ValueError):
                generated("2020~2023년 소재 논문", {"steps": [dict(op="papers", **step)]})
        paper = dict(op="papers", term="소재")
        self.assertEqual(
            generated(
                "소재 논문",
                {"steps": [paper]},
                rejected={"steps": [dict(paper, years=[2021, 2025])]},
            ),
            [paper],
        )
        self.assertEqual(
            generated("2015년 소재 논문", {"steps": [dict(paper, years=[2015, 2015])]})[0]["years"],
            [2015, 2015],
        )
        with self.assertRaises(ValueError):
            validate({"steps": [dict(op="news", term="기술", field="affiliation")]})

    def test_match_scope_for_short_titles(self):
        for name in ("재생에너지", "배터리", "금속 산화물"):
            topic = {"steps": [dict(op="papers", term=name, field="topic")]}
            broad = {"steps": [dict(op="papers", term=name, field="all")]}
            step = generated(name + " 논문", topic, rejected=broad)[0]
            self.assertEqual(step["field"], "topic")
            step = generated(name + " 관련 논문", broad, rejected=topic)[0]
            self.assertEqual(step["field"], "all")

    def test_linked_and_direct_documents(self):
        paper = dict(op="papers", term="연구소")
        steps = generated(
            "연구소 관련 논문 요약",
            {"steps": [paper, {"op": "summary", "from": 1, "target": "papers"}]},
            rejected={"steps": [paper]},
        )
        self.assertEqual(steps[0]["field"], "all")
        self.assertEqual(steps[1], {"op": "summary", "from": 1, "target": "papers"})
        with self.assertRaises(ValueError):
            generated("연구소 관련 논문 요약", {"steps": [dict(op="paper_count", years=[2010, 2020])]})
        calls = []

        def db(name, args):
            calls.append((name, args))
            if name == "companies":
                return data([dict(code="000001", company="연구소")])
            return data([dict(cn="P1", title="논문", abstract="근거가 있는 연구 초록입니다. " * 5)])

        result, _ = run([dict(op="companies", names=["연구소"]), {"op": "papers", "from": 1}], db)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(calls[-1], ("papers", dict(term="연구소", field="affiliation")))

    def test_local_match_labels_and_dates(self):
        store = Store.__new__(Store)
        store.db = sqlite3.connect(":memory:")
        self.addCleanup(store.db.close)
        store.db.row_factory = sqlite3.Row
        store.sources = {"corpus": "now"}
        store.meta = {"release": "sample"}
        store.ranges = {"papers": [1990, 2026]}
        store.db.executescript("""
            CREATE TABLE papers(cn,year,title,keyword,abstract,affiliation,citations,origin);
            INSERT INTO papers VALUES
            ('A',2007,'분석','방법',NULL,'샘플 연구소',0,'x'),
            ('B',2014,'회로',NULL,'샘플연구소 장비 사용',NULL,0,'x'),
            ('C',2021,'샘플연구소를 다룬 연구','샘플연구소',NULL,NULL,0,'x');
        """)

        def papers(**opts):
            return {
                r["cn"]: r["basis"] for r in store("papers", dict(term="샘플연구소", **opts))["rows"]
            }

        self.assertEqual(papers(field="all"), {"A": "저자 소속", "B": "초록", "C": "제목 · 키워드"})
        self.assertEqual(papers(field="all", years=[2010, 2020]), {"B": "초록"})
        self.assertEqual(papers(field="affiliation"), {"A": "저자 소속"})
        self.assertEqual(store("papers", dict(term="샘플연구소", field="all", limit=1))["matched"], 3)
        self.assertEqual(papers(), {"C": "제목 · 키워드"})


class Comparison(unittest.TestCase):
    steps = [
        {"op": "papers", "term": "분석", "field": "all"},
        {"op": "papers", "term": "소재", "field": "all"},
        {"op": "summary", "from": [1, 2], "target": "papers"},
    ]

    @staticmethod
    def docs(term):
        return [
            dict(
                cn=f"{term}-{n}",
                title=f"{term} {n}",
                basis="저자 소속",
                abstract=f"{term}의 실험 조건과 관찰 결과를 제시했다. " * 4 + str(n),
            )
            for n in range(9)
        ]

    def test_parallel_evidence_and_references(self):
        plan = generated("분석 관련 논문과 소재 관련 논문을 비교 요약", {"steps": self.steps})

        def summarize(docs):
            self.assertEqual([d["subject"] for d in docs], ["분석"] * 4 + ["소재"] * 4)
            self.assertIn("comparison", document_messages("비교", docs, "papers")[0]["content"])

            def answer(ids, comparison):
                return document_text(
                    json.dumps(
                        {
                            "items": [{"id": i, "text": "요약", "sentence": 1} for i in ids],
                            "comparison": comparison,
                        }
                    ),
                    docs,
                    "papers",
                )

            with self.assertRaises(ValueError):
                answer([1, 2], "분석과 소재 비교")
            with self.assertRaises(ValueError):
                answer([1, 5], "소재 비교")
            return answer([1, 5], "분석과 소재 비교")

        v, output = run(plan, lambda n, a: data(self.docs(a["term"])), generate=summarize)
        self.assertEqual(v["state"], "complete")
        self.assertEqual(len(v["trace"]), 2)
        self.assertEqual(v["executionPlan"]["nodes"][-1]["after"], [1, 2])
        self.assertEqual({r["subject"] for r in output["rows"]}, {"분석", "소재"})
        self.assertIn("분석과 소재 비교", v["blocks"][0]["value"])

    def test_sparse_and_missing_groups(self):
        for a in ([], [dict(cn="p", title="제목만", abstract=None)]):
            v, _ = run(
                self.steps,
                lambda n, b: data(a if b["term"] == "분석" else self.docs("소재")),
                generate=lambda rows: self.fail("one-sided comparison"),
            )
            self.assertEqual(v["state"], "partial")
            self.assertEqual(len(v["trace"]), 2)
            self.assertTrue(any("소재" in block["title"] for block in v["blocks"]))

    def test_invalid_comparison_contract(self):
        for invalid in ([1, 1], [0, 2], [True, 2], [1, 3], ["1", 2], [1]):
            with self.assertRaises(ValueError):
                validate(
                    {"steps": self.steps[:2] + [{"op": "summary", "target": "papers", "from": invalid}]}
                )
        with self.assertRaises(ValueError):
            validate(
                {
                    "steps": [
                        self.steps[0],
                        dict(op="news_counts", term="에너지", by="year"),
                        self.steps[-1],
                    ]
                }
            )
        with self.assertRaises(ValueError):
            validate({"steps": self.steps[:2] + [{"op": "compare", "from": [1, 2]}]})

    def test_separate_summary_steps_can_be_coalesced(self):
        separate = [
            self.steps[0],
            {"op": "summary", "target": "papers", "from": 1},
            self.steps[1],
            {"op": "summary", "target": "papers", "from": 3},
            {"op": "gap", "key": "summary", "from": [2, 4]},
        ]
        plan = generated(
            "분석과 소재 관련 논문을 각각 요약해서 비교",
            {"steps": self.steps},
            rejected={"steps": separate},
        )
        self.assertEqual(plan, self.steps)


class MixedEvidence(unittest.TestCase):
    request = "에너지 논문과 뉴스를 근거로 연구 목표를 제안해줘"
    papers = dict(op="papers", term="에너지", years=[2021, 2024], field="topic")
    news = dict(op="news", term="에너지", years=[2025, 2025], field="all")
    final = {"op": "summary", "from": [1, 2], "target": "mixed"}
    rows = {
        "papers": [dict(cn="c", title="전지", year=2021, abstract="온도별 저항 차이를 확인했다. " * 6)],
        "news": [
            dict(
                uid="u",
                title="전지 수요",
                date="2025-02-01",
                media="일간",
                body="저온의 전지 수명이 관심사다. " * 6,
                url="https://example.org",
            )
        ],
    }

    def test_real_model_plan_shapes(self):
        dated = "2021~2024년 에너지 논문과 2025년 에너지 뉴스를 근거로 연구 목표를 제안해줘"
        for raw in (
            [self.papers, self.news, dict(self.final, target="articles")],
            [
                self.papers,
                self.news,
                {"op": "summary", "from": 1, "target": "papers"},
                {"op": "summary", "from": 2, "target": "articles"},
            ],
            [self.news, {"op": "summary", "from": 1}, self.papers, {"op": "summary", "from": 3}],
        ):
            expected = [s for s in raw if s["op"] != "summary"] + [self.final]
            actual = generated(dated, {"steps": expected}, rejected={"steps": raw})
            self.assertEqual(actual, expected)
        for raw in (
            [self.news, self.final],
            [self.papers, self.news, dict(self.final, target="articles")],
        ):
            with self.assertRaises(ValueError):
                decode(json.dumps(dict(steps=raw)))
        # The request, not the historic writer label, requires a full news article.
        for target in ("mixed", "synthesis", None):
            last = dict(self.final, target=target)
            if not target:
                last.pop("target")
            raw = [self.papers, dict(op="news_counts", term="에너지"), last]
            with self.assertRaisesRegex(ValueError, "news"):
                check_proposal(self.request, dict(steps=raw), {})
        with self.assertRaises(ValueError):
            generated(self.request, {"steps": [self.news, {"op": "summary", "from": 1}]})
        with self.assertRaises(ValueError):
            wrong = dict(self.final, **{"from": [1, 9]})
            generated(self.request, {"steps": [self.news, self.papers, wrong]})

    def test_fused_versions_do_not_reach_the_writer(self):
        source = "ABC32세대ABC4E5세대 제품과 LiFePO4, 5G를 검토했다."
        article = dict(self.rows["news"][0], body=source)
        prompt = document_messages(self.request, [article], "mixed")[1]["content"]
        self.assertNotIn("ABC32", prompt)
        self.assertIn("ABC 제품과 LiFePO4, 5G", prompt)
        self.assertEqual(article["body"], source)

    def test_two_source_citations(self):
        def analyze(docs):
            self.assertEqual(len(docs), 2)
            self.assertIn("synthesis", document_messages(self.request, docs, "mixed")[0]["content"])
            packet = dict(
                items=[dict(id=1, sentence=1), dict(id=2, sentence=1)],
                synthesis="저항 차이 [1]와 수명 문제 [2]",
                goal="저항을 줄인다",
                test="온도별로 대조한다",
            )
            for change in (
                dict(synthesis="단일 근거 [1]"),
                dict(synthesis="[1][2][3]"),
                dict(synthesis="출하량이 75% 감소했다 [1][2]"),
                dict(goal=""),
                dict(items=[dict(id=1, sentence=50)]),
            ):
                with self.assertRaises(ValueError):
                    document_text(json.dumps(packet | change), docs, "mixed", self.request)
            return document_text(json.dumps(packet), docs, "mixed", self.request)

        result, _ = run(
            [self.papers, self.news, self.final], lambda n, a: data(self.rows[n]), generate=analyze
        )
        self.assertEqual(result["state"], "complete")
        self.assertIn("검증 방법 제안", result["blocks"][0]["value"])
        self.assertEqual(result["blocks"][1]["rowLinks"], [None, "https://example.org"])
        self.assertEqual([x["tool"] for x in result["trace"]], ["papers", "news"])
        for empty in [[], [dict(uid="u", body="", title="제목")]]:
            result, _ = run(
                [self.papers, self.news, self.final],
                lambda n, a: data(empty if n == "news" else self.rows[n]),
                generate=lambda _: self.fail("isolated evidence"),
            )
            self.assertEqual(result["state"], "partial")


class ArticlePlans(unittest.TestCase):
    counts = dict(
        op="news_counts", term="풍력", years=[2024, 2024], months=[4, 9], field="all", by="month"
    )
    summary = {"op": "summary", "from": 1}
    article = dict(op="news", term="풍력", years=[2024, 2024], months=[4, 9], field="all", limit=8)

    def test_counts_and_bodies_are_distinct(self):
        for q in ("풍력 뉴스의 내용요약", "집계가 아닌 풍력 기사 요약"):
            plan = generated(
                q,
                {"steps": [self.article, self.summary]},
                rejected={"steps": [self.counts, self.summary]},
            )
            self.assertEqual(
                plan[0],
                dict(op="news", term="풍력", years=[2024, 2024], months=[4, 9], field="all", limit=8),
            )
            self.assertEqual(plan[1]["target"], "articles")
        self.assertEqual(generated("풍력 기사 집계", {"steps": [self.counts]}), [self.counts])
        table = generated(
            "풍력 뉴스 건수 추이 요약", {"steps": [self.counts, dict(self.summary, target="table")]}
        )
        self.assertEqual(table[1]["target"], "table")
        self.assertEqual(generated("풍력 기사 본문은 제외하고 건수 추이 요약", {"steps": table}), table)
        rows = [dict(period="2024-04", count=12), dict(period="2024-05", count=7)]
        result, _ = run(
            table,
            lambda *_: data(rows),
            generate=lambda sample: " → ".join(str(row["count"]) for row in sample),
        )
        self.assertEqual(result["state"], "complete")
        self.assertIn("12 → 7", [b.get("value") for b in result["blocks"]])
        both = generated(
            "풍력 뉴스 집계와 기사 내용 요약",
            {"steps": [self.counts, self.article, {"op": "summary", "from": 2}]},
            rejected={"steps": [self.counts, self.summary]},
        )
        self.assertEqual([s["op"] for s in both], ["news_counts", "news", "summary"])
        self.assertEqual(both[-1]["from"], 2)

    def test_followup_and_selected_month(self):
        result, previous = run([self.counts], lambda *_: data([dict(period="2024-06", count=25)]))
        self.assertEqual(result["state"], "complete")
        first = dict(op="previous")
        plan = generated(
            "위 뉴스 내용 요약",
            {
                "steps": [
                    first,
                    {"op": "news", "from": 1, "limit": 8, "months": [4, 9], "years": [2024, 2024]},
                    {"op": "summary", "from": 2},
                ]
            },
            rejected={"steps": [first, self.summary]},
            previous=previous,
        )
        self.assertEqual(plan[1], {**self.article, "from": 1})
        self.assertEqual(plan[2]["target"], "articles")
        rank = {"op": "rank", "from": 1, "key": "count", "k": 1}
        steps = generated(
            "풍력 뉴스가 최다인 달의 기사 내용 요약",
            {"steps": [self.counts, rank, {**self.article, "from": 2}, {"op": "summary", "from": 3}]},
            rejected={"steps": [self.counts, rank, {"op": "summary", "from": 2}]},
        )
        self.assertEqual(steps[2]["from"], 2)

        def db(name, args):
            if name == "news_counts":
                return data([dict(period="2024-05", count=1), dict(period="2024-08", count=12)])
            self.assertEqual(args["months"], [8, 8])
            return data([dict(uid="n", title="풍력", body="발전기에 대한 설명입니다. " * 6)])

        result, _ = run(steps, db, generate=lambda docs: "[1] " + docs[0]["body"])
        self.assertEqual(result["state"], "complete")
        self.assertIn("기사 내용", result["blocks"][0]["title"])


class Evidence(unittest.TestCase):
    paper = dict(
        cn="C",
        title="광학센서 실험",
        year=2010,
        basis="저자 소속",
        abstract="광학센서의 온도 민감도를 측정했다. " * 5,
    )
    news = dict(uid="N", title="신규 발표", body="에너지 생산 시설을 가동했다. " * 5)

    def test_table_writer_retries_bad_row_and_blocks_unverified_answer(self):
        rows = [{"year": 2024, "count": 3}]
        replies = iter(["[4] 없는 행", "[1] 3건"])
        answer = summarize_table("집계 결과", rows, lambda *_: next(replies))
        self.assertEqual(answer, "[1] 3건")
        with self.assertRaises(ValueError):
            summarize_table("집계 결과", rows, lambda *_: "[0] 잘못된 행")

    def test_document_writer_checks_the_selected_excerpt_before_acceptance(self):
        metrics, phases = {}, []
        replies = iter(
            [
                '{"items":[{"id":1,"sentence":99,"text":"잘못된 인용"}]}',
                '{"items":[{"id":1,"sentence":1,"text":"광학센서의 온도 민감도를 측정했다."}]}',
            ]
        )
        answer = summarize_documents(
            "광학 논문의 핵심 내용",
            [self.paper],
            lambda *_: next(replies),
            metrics,
            phases.append,
            papers=1,
            articles=0,
            advise=False,
            profile=False,
        )
        self.assertIn("온도 민감도", answer["text"])
        self.assertEqual(metrics["paper_abstracts"], 1)
        self.assertEqual(len(metrics["summary_checks"]), 1)
        self.assertEqual(len(phases), 1)

    def test_missing_and_duplicate_abstract(self):
        missing = dict(cn="D", title="제목만", abstract=None)
        rows = [self.paper, missing]
        self.assertEqual(select_documents(rows + [self.paper], "papers"), [self.paper])
        source = dict(op="papers", term="광학")
        steps = generated(
            "광학 논문 요약",
            {"steps": [source, {"op": "summary", "from": 1, "target": "papers"}]},
            rejected={"steps": [source]},
        )
        result, _ = run(steps, lambda *_: data(rows), generate=lambda docs: docs[0]["abstract"])
        self.assertEqual(result["state"], "complete")
        self.assertIn("초록 부족 1편 제외", result["blocks"][0]["title"])
        result, _ = run(
            steps, lambda *_: data([missing]), generate=lambda docs: self.fail("no evidence")
        )
        self.assertEqual(result["state"], "partial")
        with self.assertRaises(ValueError):
            select_documents([dict(period="2024", count=2)], "articles")

    def test_single_excerpt_constraints(self):
        rows = [self.news, dict(self.news, uid="B", body="구두점이 없는 한 문단")]
        guide = document_messages("근거", rows, "articles")[0]["content"]
        self.assertIn("id=2 → sentence=1만 허용", guide)
        with self.assertRaises(ValueError):
            document_text('{"items":[{"id":2,"sentence":2,"text":"요약"}]}', rows, "articles")

    def test_partial_articles_cannot_complete_or_prove_a_comparison(self):
        rows = [
            self.news,
            dict(self.news, uid="B", title="시설 변경", body="발전회사는 태양광 설치를 마쳤다. " * 6),
        ]
        good = {"id": 2, "sentence": 1, "text": "발전회사는 태양광 설치를 마쳤다."}
        drafts = [json.dumps({"items": [dict(good, id=1, sentence=90), good, good]})]
        report = partial_articles(drafts, rows)
        self.assertEqual(list(report["excerpts"]), [2])
        self.assertIsNone(partial_articles(drafts, [dict(r, subject=r["uid"]) for r in rows]))
        self.assertIsNone(partial_articles(['{"items":'], rows))
        self.assertIsNone(
            partial_articles(
                [json.dumps({"items": [dict(good, text="발전회사는 태양광 90건을 설치했다.")]})], rows
            )
        )
        steps = [
            dict(op="news", term="시설", limit=2),
            {"op": "summary", "from": 1, "target": "articles"},
        ]
        answer, _ = run(steps, lambda *_: data(rows), generate=lambda docs: report)
        self.assertEqual(answer["state"], "partial")
        self.assertEqual(answer["executionPlan"]["nodes"][-1]["status"], "일부 확인")

    def test_verify_source(self):
        for target, row, quote in (
            ("articles", self.news, "생산 시설을 가동했다"),
            ("papers", self.paper, "온도 민감도를 측정했다"),
        ):

            def payload(n):
                return json.dumps(dict(items=[dict(id=1, sentence=n, text="요약 결과입니다.")]))

            self.assertIn(quote, document_messages("요약", [row], target)[1]["content"])
            result = document_text(payload(1), [row], target)
            self.assertIn("[1]", result["text"])
            self.assertIn(quote, result["excerpts"][1])
            self.assertIn(result["excerpts"][1], row.get("body", row.get("abstract")))
            for invalid in (True, 0, 99, "1"):
                with self.assertRaises(ValueError):
                    document_text(payload(invalid), [row], target)


if __name__ == "__main__":
    unittest.main()
