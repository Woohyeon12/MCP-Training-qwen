import unittest

from chat.tests.planner_fixture import plan
from core.operations import calculate
from core.schema import decode, validate
from serving.engine import run


class Tables(unittest.TestCase):
    def test_invalid(self):
        for steps in [
            [dict(op="filter", key="count", value=1)],
            [{"op": "stats", "from": 1}],
            [dict(op="companies", names=["demo"], sql="drop")],
            [dict(op="filings", codes=["123456"])],
            [dict(op="similar", domain="paper", term="t", k=-1)],
        ]:
            with self.assertRaises(ValueError):
                validate({"steps": steps})
        with self.assertRaisesRegex(ValueError, "중복 필드"):
            decode('{"steps":[],"steps":[{"op":"answer"}]}')

    def test_independent_document_queries_with_unset_options(self):
        steps = [
            {"op": "patents", "term": "풍력", "from": None, "number": None, "years": None, "limit": 10},
            {"op": "news", "term": "풍력", "field": "title", "years": None, "months": None, "limit": 10},
        ]
        for pair in (steps, steps[::-1]):
            raw = {"steps": pair}
            with self.assertRaises(ValueError):
                validate(raw)
            expected = [{k: v for k, v in s.items() if v is not None} for s in pair]
            chosen = plan("풍력 관련 특허나 뉴스", {"steps": expected}, rejected=raw)
            self.assertEqual(chosen, expected)
            result, _ = run(
                chosen, lambda name, args: dict(rows=[{"title": name}], source="fixture", asof="now")
            )
            self.assertEqual(result["state"], "complete")
            self.assertEqual(result["executionPlan"]["max_depth"], 1)
            self.assertEqual([t["tool"] for t in result["trace"]], [s["op"] for s in pair])

    def test_do_not_discard_explicit_constraints_or_damaged_references(self):
        read = dict(op="patents", term="센서")
        for bad in ({"from": 0}, {"from": False}, {"from": 1}, {"from": []}, {"unexpected": None}):
            with self.assertRaises(ValueError):
                plan("센서 특허", {"steps": [read | bad]})
        for question, steps in [
            ("2024년 센서 특허", [dict(read, years=None)]),
            ("센서 뉴스 4월", [dict(op="news", term="센서", months=None)]),
            ("회사 특허", [dict(op="companies", names=["연구소"]), read | {"from": None}]),
            ("센서 특허", [{"op": "patents", "from": None}]),
            ("센서 기사 요약", [dict(op="news", term="센서"), {"op": "summary", "from": None}]),
        ]:
            with self.assertRaises(ValueError):
                plan(question, {"steps": steps})
        scoped = [
            dict(op="companies", names=["연구소"]),
            read | {"from": 1, "years": [2024, 2024], "limit": 3},
        ]
        self.assertEqual(plan("2024년 연구소의 센서 특허 3건", {"steps": scoped}), scoped)

    def test_parallel_reads_keep_the_requested_years(self):
        pair = [dict(op=op, term="에너지", limit=3) for op in ("patents", "news")]

        for q, steps, expected in [
            ("2024년 에너지 특허와 뉴스 각각 3건", [dict(s, years=[2024]) for s in pair], [2024, 2024]),
            ("2022~2023년 에너지 뉴스와 특허 3건씩", pair, [2022, 2023]),
        ]:
            self.assertEqual(plan(q, {"steps": steps}), [dict(s, years=expected) for s in pair])
        separate = [dict(pair[0], years=[2022, 2022]), dict(pair[1], years=[2023, 2024])]
        q = "2022년 에너지 특허와 2023~2024년 에너지 뉴스"
        self.assertEqual(plan(q, {"steps": separate}), separate)
        with self.assertRaises(ValueError):
            plan("2022~2024년 에너지 뉴스와 특허", {"steps": separate})

    def test_open_bounds_cannot_be_reduced_to_one_year(self):
        clarify = {"route": "clarify", "reason": "시작 연도와 종료 연도를 알려 주세요."}
        for q, doc, full_span in [
            ("2024년 이후 에너지 특허", dict(op="patents", term="에너지", years=[2024]), [2024, 2026]),
            (
                "2017년 이전 수처리 기사",
                dict(op="news", term="수처리", years=[2017, 2017]),
                [2010, 2017],
            ),
        ]:
            with self.assertRaisesRegex(ValueError, "기간"):
                plan(q, {"steps": [doc]})
            with self.assertRaisesRegex(ValueError, "기간"):
                plan(q, {"steps": [dict(doc, years=[2011, 2020])]})
            self.assertEqual(plan(q, clarify, rejected={"steps": [doc]})[0]["op"], "clarify")
            full = [dict(doc, years=full_span)]
            self.assertEqual(plan(q, {"steps": full}), full)
        closed = [dict(op="news", term="수처리", years=[2017, 2020])]
        self.assertEqual(plan("2017년부터 2020년까지 수처리 뉴스", {"steps": closed}), closed)

    def test_document_periods_follow_sources_in_either_order(self):
        question = "2017~2019년 수처리 논문 및 2020년 수처리 기사"
        paper = dict(op="papers", term="수처리", years=[2017, 2019])
        news = dict(op="news", term="수처리", years=[2020, 2020])
        for pair in ([paper, news], [news, paper]):
            self.assertEqual(plan(question, {"steps": pair}), pair)
        with self.assertRaisesRegex(ValueError, "기간"):
            plan(question, {"steps": [dict(paper, years=news["years"]), news]})

    def test_limit_never_becomes_a_patent_number(self):
        q = "2023~2024년 풍력 특허와 뉴스 각 4개"
        docs = [
            {
                "op": "patents",
                "term": "풍력",
                "number": 4,
                "limit": 4,
                "from": None,
                "years": [2023, 2024],
            },
            {"op": "news", "term": "풍력", "months": [1, 12], "limit": 4, "years": [2023, 2024]},
        ]
        expected = [dict(op=op, term="풍력", years=[2023, 2024], limit=4) for op in ("patents", "news")]
        self.assertEqual(plan(q, {"steps": expected}, rejected={"steps": docs}), expected)
        for bad in [False, 0, 5, 101, 1020221234567]:
            with self.assertRaises(ValueError):
                plan(q, {"steps": [dict(expected[0], number=bad), expected[1]]})
        with self.assertRaises(ValueError):
            plan("출원번호 4인 풍력 특허와 뉴스 4개", {"steps": docs})
        single = [dict(op="patents", number="1020221234567")]
        self.assertEqual(plan("출원번호 1020221234567 특허", {"steps": single}), single)

    def test_time(self):
        rows = [
            dict(period="2025-01", count=2),
            dict(period="2024-12", count=0),
            dict(period="2025-02", count=1),
            dict(period="2025-04", count=8),
        ]
        series = calculate(dict(op="compare"), rows)
        self.assertEqual([r["delta"] for r in series], [None, 2, -1, None])
        self.assertEqual([r["rate"] for r in series], [None, None, -50.0, None])
        self.assertEqual(len(calculate(dict(op="filter", key="delta", cmp="gt", value=0), series)), 1)

    def test_join(self):
        a = [dict(code="001200", year=2024, count=4), dict(code="001200", year=2023, count=3)]
        b = [dict(code="001200", sector="a")]
        op = dict(op="join", key="code")
        self.assertEqual([r["sector"] for r in calculate(op, a, b)], ["a", "a"])
        with self.assertRaises(ValueError):
            calculate(op, a, a)
        self.assertEqual(calculate(op, a, [dict(code="1200")]), [])
        self.assertEqual(calculate(dict(op="stats", by="code", key="count"), a)[0]["mean"], 3.5)
        self.assertEqual(len(calculate(dict(op="rank", k=1), a + a)), 2)

    def test_execute(self):
        def mock(name, args):
            return dict(
                rows=[dict(code="000011", company="A", sector="M")]
                if name == "companies"
                else [dict(code="000011", company="A", mapped=True, year=2024, count=12)],
                source="test",
                asof="test",
            )

        plan = [
            dict(op="companies", names=["A"]),
            {"op": "filings", "from": 1},
            {"op": "join", "from": 2, "right": 1, "key": "code"},
        ]
        v, output = run(plan, mock)
        self.assertEqual(v["state"], "complete")
        self.assertEqual(output["rows"][0]["sector"], "M")
        value, _ = run([{"op": "previous"}, {"op": "stats", "from": 1}], None, output)
        self.assertEqual(value["trace"], [])
        self.assertEqual(value["state"], "complete")
        v, _ = run(plan, lambda n, a: dict(rows=[], source="test", asof="test"))
        self.assertEqual(v["state"], "partial")
        self.assertNotIn("filings", [t["tool"] for t in v["trace"]])

    def test_no_unrelated_company(self):
        calls = []

        def db(name, args):
            calls.append(name)
            return dict(
                rows=[dict(period="2024-01", count=3), dict(period="2024-02", count=1)],
                source="test",
                asof="now",
            )

        v, _ = run([dict(op="news_counts", term="topic", by="month"), {"op": "compare", "from": 1}], db)
        self.assertEqual(calls, ["news_counts"])
        self.assertEqual(v["state"], "complete")


if __name__ == "__main__":
    unittest.main()
