"""Semantic contract tests using synthetic data unrelated to the comparison panel."""

import json
import sqlite3
import unittest

from chat.tests.planner_fixture import plan
from core.operations import calculate
from core.schema import decode
from serving.engine import run
from serving.planner import messages
from serving.scope import Intent, calendar, search_field
from serving.verify import buckets, record_issues, validate_plan, verify_answer
from tools.store import Store, news_predicate


class ContractTests(unittest.TestCase):
    def test_explicit_no_lookup_is_not_a_request_for_indicators(self):
        self.assertEqual(
            plan("수치를 조회하지 말고 보고서 구성을 설명해줘", {"route": "answer"}), [dict(op="answer")]
        )

    def test_article_count_change_is_not_an_indicator_value(self):
        from core.planner import value_request

        self.assertFalse(value_request("해양 뉴스를 월별로 세 줘. 증감률도 구해줘"))
        self.assertTrue(value_request("해양 뉴스에서 어획량 증감률 추이를 찾아줘"))

    def test_independent_statistics_keep_their_original_sources(self):
        rows = [
            dict(op="news_counts", term="철도", by="month", years=[2020, 2020], field="title"),
            {"op": "compare", "from": 1},
            {"op": "stats", "from": 2, "key": "delta"},
            {"op": "stats", "from": 1, "key": "count"},
        ]
        self.assertEqual(
            plan("2020년 철도 기사 월별 건수와 전월 대비 증감, 각각의 평균을 알려줘", {"steps": rows}),
            rows,
        )

    def test_year_restriction_stays_on_one_source(self):
        q = "2019년 환경 뉴스. 특허는 기간 제한 없이 찾아줘"
        self.assertEqual(Intent(q).scope("news"), dict(years=[2019, 2019]))
        self.assertEqual(Intent(q).scope("patents"), {})
        with self.assertRaises(ValueError):
            validate_plan(q, [dict(op="patents", term="환경", years=[2019, 2019])], None)

    def test_multiple_outputs_do_not_bypass_requirement_checks(self):
        raw = [
            dict(op="news_counts", term="항공", field="title", years=[2014, 2014], by="month"),
            {"op": "compare", "from": 1},
            {"op": "rank", "from": 1, "key": "count", "k": 1},
        ]
        corrected = [dict(raw[0], years=[2017, 2017]), *raw[1:]]
        result = plan(
            "2017년 항공 기사 월별 건수와 최다 월, 전월 대비 증감을 보여줘",
            {"steps": corrected},
            rejected={"steps": raw},
        )
        self.assertEqual(result, corrected)

    def test_model_output_repaired_but_explicit_json_stays_strict(self):
        company = dict(op="companies", names=["조해산업"])
        bad = {"steps": [company, {"op": "summary", "from": 1, "target": "companies"}]}
        with self.assertRaises(ValueError):
            decode(json.dumps(bad))
        corrected = [company, {"op": "summary", "from": 1, "target": "table"}]
        result = plan("조해산업의 등록 업종 표를 요약해 줘", {"steps": corrected}, rejected=bad)
        self.assertEqual(result, corrected)

    def test_profile_does_not_need_a_stock_code_to_read_news(self):
        company = dict(op="companies", names=["조해산업"])
        p = plan(
            "조해산업이 뭐 하는 회사인지 종합적으로 설명해줘",
            {
                "steps": [
                    company,
                    dict(op="news", term="조해산업", field="title", limit=10),
                    {"op": "summary", "from": 2, "target": "articles"},
                ]
            },
            rejected={"steps": [company, {"op": "summary", "from": 1, "target": "companies"}]},
        )
        self.assertEqual([s["op"] for s in p], ["companies", "news", "summary"])
        self.assertNotIn("from", p[1])
        self.assertEqual(p[-1], {"op": "summary", "from": 2, "target": "articles"})

    def test_count_is_not_an_adjective(self):
        self.assertEqual(Intent("로봇과 비슷한 기사 6건").cap, 6)
        self.assertEqual(Intent("조선업 뉴스 한 건").cap, 1)

    def test_decision_time_does_not_follow_publication_date(self):
        import re

        from tools.news_values import announcements

        r = dict(title="통화 정책", date="2025-03-19", media="간행물", uid="abc", url="")

        def get(body):
            return list(announcements(dict(r, body=body), re.compile("기준금리"), "중앙은행"))

        self.assertFalse(get("2022년 중앙은행은 기준금리를 연 3.5%로 동결했다."))
        self.assertEqual(get("중앙은행은 기준금리를 연 3.5%로 동결했다.")[0]["value"], 3.5)

    def test_prompt_has_no_planner_labels_or_model_identifier(self):
        ranges = {"news": ["2018-01-01", "2020-01-03"]}
        prompt = messages("강수량 기사 월별 추이", {"ranges": ranges})
        self.assertEqual([t["role"] for t in prompt], ["system", "user"])
        self.assertEqual(prompt[1]["content"], "강수량 기사 월별 추이")
        self.assertIn("2018-01-01", prompt[0]["content"])
        self.assertNotIn("강수량", prompt[0]["content"])
        self.assertIn('"steps"', prompt[0]["content"])


class CalendarTests(unittest.TestCase):
    def test_half_year_and_quarters(self):
        for year in (1998, 2019, 2037):
            for season in range(1, 5):
                row = calendar(f"{year}년 {season}분기")
                self.assertEqual(row["months"], [3 * season - 2, 3 * season])
            self.assertEqual(calendar(f"{year}년 하반기")["months"], [7, 12])

    def test_year_boundary(self):
        s = calendar("2016년 12월부터 2017년 3월까지")
        self.assertEqual(
            buckets(dict(op="news_counts", by="month", **s)),
            {"2016-12", "2017-01", "2017-02", "2017-03"},
        )

    def test_nonconsecutive(self):
        row = calendar("2009년과 2019년 두 해만")
        self.assertEqual(buckets(dict(op="news_counts", by="year", **row)), {"2009", "2019"})

    def test_independent_sources(self):
        news, papers = dict(op="news", term="항만"), dict(op="papers", term="항만")
        p = plan(
            "2017년 항만 뉴스 5건, 2019년 항만 관련 논문 2편",
            {
                "steps": [
                    dict(news, years=[2017, 2017], limit=5),
                    dict(papers, years=[2019, 2019], limit=2),
                ]
            },
            rejected={"steps": [news, papers]},
        )
        self.assertEqual([(x["years"], x["limit"]) for x in p], [([2017, 2017], 5), ([2019, 2019], 2)])

    def test_incomplete_calendar(self):
        steps = [dict(op="news_counts", term="건설", years=[2013, 2013], months=[1, 2], by="month")]

        def missing(*_):
            return dict(rows=[dict(period="2013-02", count=5)], source="example", asof="now")

        answer, output = run(steps, missing, verify_scope=True)
        self.assertEqual(answer["state"], "partial")
        self.assertFalse(output["result_complete"])


class AggregationTests(unittest.TestCase):
    def test_gap_and_cumulative_differ(self):
        rows = [
            dict(company=c, code=c, year=y, count=x)
            for c, y, x in [("가", 2016, 2), ("가", 2017, 6), ("나", 2016, 4), ("나", 2017, 5)]
        ]
        self.assertEqual([x["gap"] for x in calculate({"op": "gap"}, rows)], [2, 1])
        self.assertEqual(calculate({"op": "total_gap"}, rows)[0]["gap"], 1)
        with self.assertRaises(ValueError):
            calculate({"op": "total_gap"}, rows[:-1])

    def test_share_keeps_zero_and_rejects_zero_denominator(self):
        step = dict(op="share", key="count")
        self.assertEqual(
            [r["share"] for r in calculate(step, [dict(count=x) for x in [0, 1, 3]])], [0, 25, 75]
        )
        with self.assertRaises(ValueError):
            calculate(step, [dict(count=0)])

    def test_decrease_uses_absolute_delta(self):
        counts = dict(op="news_counts", term="항공")
        p = plan(
            "2018년 항공 뉴스가 직전 달보다 가장 많이 줄어든 달",
            {
                "steps": [
                    dict(counts, by="month", years=[2018, 2018]),
                    {"op": "compare", "from": 1},
                    {"op": "filter", "from": 2, "key": "delta", "cmp": "lt", "value": 0},
                    {"op": "rank", "from": 3, "key": "delta", "order": "asc", "k": 1},
                ]
            },
            rejected={"steps": [counts, {"op": "rank", "from": 1, "key": "count"}]},
        )
        self.assertEqual([s["op"] for s in p], ["news_counts", "compare", "filter", "rank"])
        self.assertEqual((p[-1]["order"], p[-1]["key"]), ("asc", "delta"))
        rows = [dict(period=f"2018-0{i}", count=n) for i, n in enumerate((8, 4, 1, 12), 1)]
        result = run(p, lambda *_: dict(rows=rows, source="example", asof="now"))[1]
        self.assertEqual([r["period"] for r in result["rows"]], ["2018-02"])

    def test_inclusive_threshold(self):
        for op, expected in [("이상", "ge"), ("이하", "le"), ("초과", "gt"), ("미만", "lt")]:
            req = Intent("해운 기사 중 월 7건 " + op + "인 달")
            self.assertEqual(req.limit_filter, dict(key="count", value=7, cmp=expected))

    def test_follow_up(self):
        prev = dict(
            rows=[dict(period="2017-09", count=1)],
            news_filter=dict(term="항만", years=[2017, 2017], field="title"),
            sources=[],
        )
        first = dict(op="previous")
        p = plan(
            "그중 최근 기사 네 건",
            {"steps": [first, {"op": "news", "from": 1, "limit": 4}]},
            previous=prev,
            rejected={"steps": [first]},
        )
        calls = []

        def read(tool, args):
            calls.append((tool, args))
            return dict(rows=[], source="example", asof="now")

        run(p, read, prev)
        self.assertEqual(calls, [("news", dict(limit=4, months=[9, 9], **prev["news_filter"]))])
        p = plan(
            "앞에서 본 표의 전년 대비 증감을 보여줘",
            {"steps": [first, {"op": "compare", "from": 1}]},
            previous=prev,
            rejected={"steps": [first]},
        )
        self.assertEqual(p[1], {"op": "compare", "from": 1})

    def test_group_and_one_company(self):
        p = plan(
            "2015년 한빛 그룹 전체 출원 건수와 오름 단독 출원 건수",
            {
                "steps": [
                    dict(op="group_filings", group="한빛"),
                    dict(op="companies", names=["오름"]),
                    {"op": "filings", "from": 2},
                ]
            },
            rejected={
                "steps": [
                    dict(op="companies", names=["한빛 그룹", "오름"]),
                    {"op": "filings", "from": 1},
                ]
            },
        )
        self.assertEqual([s["op"] for s in p], ["group_filings", "companies", "filings"])
        self.assertEqual((p[0]["group"], p[1]["names"], p[2]["from"]), ("한빛", ["오름"], 2))
        self.assertEqual(p[0]["years"], p[2]["years"])
        self.assertEqual(p[2]["years"], [2015, 2015])

    def test_unavailable_column(self):
        with self.assertRaises(ValueError):
            validate_plan(
                "해양 논문 순위",
                [dict(op="papers", term="해양"), {"op": "rank", "from": 1, "key": "count"}],
                None,
            )

    def test_empty_unsupported(self):
        steps = plan(
            "실시간 현재가 조회",
            {"route": "clarify", "reason": "실시간 시세는 지원하지 않습니다."},
            rejected={"route": "answer"},
        )
        self.assertEqual(steps[0]["op"], "clarify")
        with self.assertRaises(ValueError):
            decode('{"steps":[{"op":"patents","number":"2"}]}')

    def test_wrong_document(self):
        result = list(record_issues([dict(op="papers", cn="EX123456")], {1: [dict(cn="EX123455")]}))
        self.assertTrue(result)

    def test_missing_independent_branch(self):
        a = dict(state="complete", blocks=[{}], executionPlan=dict(nodes=[dict(status="완료")]))
        output = dict(result_complete=True, rows=[{}])
        verify_answer("전력 관련 논문과 특허", [dict(op="papers", term="전력")], a, output)
        self.assertEqual(a["state"], "partial")
        self.assertFalse(output["result_complete"])


class ReaderTests(unittest.TestCase):
    def test_topic_search_and_explicit_field(self):
        self.assertEqual(search_field("저장장치 관련된 뉴스", "news"), "all")
        self.assertEqual(search_field("제목에 저장장치 관련된 뉴스", "news"), "title")
        self.assertEqual(search_field("본문에 저장장치 관련 기사", "news"), "content")

    def test_word_boundaries_precede_limits_and_grouping(self):
        self.db.execute("CREATE TABLE news(uid,date,title,media,url,body,origin)")
        for i, body in enumerate(
            [
                "cloud",
                "speaker",
                "안내 Cloud가 공개됨",
                "cloud-제품",
                "클라우드LOUD",
                "설명 " * 700 + "LOUD 모델",
            ]
        ):
            self.db.execute(
                "INSERT INTO news VALUES(?, ?, ?, 'media', 'url', ?, NULL)",
                (str(i), f"2025-03-0{i + 1}", str(i), body),
            )
        rd = Store.__new__(Store)
        rd.db = self.db
        rd.sources = {"news": "now"}
        rd.meta = {"release": "example"}
        rd.ranges = {"news": ["2025-01-01", "2025-12-31"]}
        args = dict(term="loud", field="all")
        rows = rd("news", dict(**args, limit=1))
        self.assertEqual(rows["matched"], 2)
        self.assertIn("LOUD 모델", rows["rows"][0]["body"])
        self.assertIn("본문", rows["rows"][0]["basis"])
        self.assertEqual(rd("news_counts", dict(**args, by="year"))["rows"][0]["count"], 2)
        self.assertEqual(
            rd("news", dict(term="모델", also=["loud"], field="all", logic="or"))["matched"], 2
        )
        self.assertEqual(rd("news", dict(term="모델", exclude=["loud"], field="all"))["matched"], 0)

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row

    def test_predicates_are_row_based_and_literal(self):
        self.db.execute("CREATE TABLE t(title,body)")
        self.db.executemany(
            "INSERT INTO t VALUES (?,?)", [("해운", "철도"), ("항공", "철도"), ("해운", None)]
        )

        def count(**args):
            clauses, params = news_predicate(["title", "body"], dict(term="해운", **args))
            return self.db.execute(
                "SELECT count(*) FROM t WHERE " + " AND ".join(clauses), params
            ).fetchone()[0]

        self.assertEqual(count(also=["철도"], logic="and"), 1)
        self.assertEqual(count(also=["철도"], logic="or"), 3)
        self.assertEqual(count(exclude=["철도"]), 1)

    def test_ranking_happens_before_pagination(self):
        rd = Store.__new__(Store)
        rd.db = self.db
        rd.sources = {"corpus": "now"}
        rd.meta = {"release": "example"}
        rd.ranges = {"papers": [1990, 2025]}
        self.db.execute(
            "CREATE TABLE papers(cn,year,title,keyword,abstract,affiliation,citations,origin)"
        )
        self.db.executemany(
            "INSERT INTO papers VALUES(?,?,?,?,?,?,?,?)",
            [(str(n), 1991 + n, "수력", None, None, None, 90 if n < 2 else 0, "x") for n in range(27)],
        )
        result = rd("papers", dict(term="수력", field="topic", top_cited=1))
        self.assertEqual({r["cn"] for r in result["rows"]}, {"0", "1"})
        self.assertEqual(result["matched"], 27)


if __name__ == "__main__":
    unittest.main()
