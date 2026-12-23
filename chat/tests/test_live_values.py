"""Exercise the news reader, evidence selection and execution without touching a real DB."""

import json
import sqlite3
import unittest
from unittest.mock import patch

from core.planner import decode
from core.schema import validate
from generation.dataset import freeze
from serving.engine import run
from serving.indicators import series, value_selector
from tools.news_values import collect


class ReportedValues(unittest.TestCase):
    step = dict(op="news_values", term="물동량", measure="change")

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE news(uid INTEGER PRIMARY KEY,date,title,body,url,media)")

    def article(self, body, date="2025-03-02"):
        self.db.execute(
            "INSERT INTO news(date,title,body,url,media) VALUES (?, '항만 동향',?,'https://example.org/','신문')",
            (date, body),
        )

    def test_counts_are_not_observations(self):
        raw = '{"steps":[{"op":"news_counts","term":"운임"}]}'
        with self.assertRaises(ValueError):
            decode(raw, question="언급 횟수 말고 운임의 추이")
        self.assertEqual(decode(raw, question="운임 기사 수 증가율")[0]["op"], "news_counts")
        for s in [
            dict(self.step, measure="xx"),
            dict(self.step, field="title"),
            dict(op="news_values", term="운임"),
        ]:
            self.assertRaises(ValueError, validate, {"steps": [s]})

    def test_change_word_and_time_grain_are_separate(self):
        raw = '{"steps":[{"op":"news_values","term":"물동량 증가율","measure":"change","by":"month"}]}'
        plan = decode(raw, question="기사에서 물동량 증가율의 월별 추이를 찾아줘")
        self.assertEqual(plan, [dict(self.step, by="month")])
        self.article("2월 물동량은 전년 대비 –7.1%를 기록했다.")
        self.article("작년 물동량은 전년 대비 1.2% 늘었다.")
        self.article("1월 1~20일 물동량은 전년 동기 대비 5% 증가했다.")
        rows, _ = collect(self.db, plan[0])
        self.assertEqual(len(rows), 1)
        selected, _ = series('{"metric":"물동량 전년 대비 증감률","ids":[1]}', rows, plan[0])
        self.assertEqual([(r["period"], r["value"]) for r in selected], [("2025-02", -7.1)])
        self.assertRaises(ValueError, validate, dict(steps=[dict(self.step, by="week")]))

    def test_measures_dates_and_quotes(self):
        self.article("지난달 물동량은 전년 동월 대비 2.8% 하락했다.", "2025-01-05")
        self.article("물동량은 2월에 전년 대비 4.2% 증가했다.")
        self.article("올해 2월 물동량 증가율은 전월 대비 1.3%p 낮아졌다.")
        self.article("지난달 물동량은 전년 대비 35 상승했다.")
        self.article("2월 물동량 증가율은 2.4%p 낮아졌다.")
        self.article("2월 물동량은 전년 대비 7% 오를 것으로 예상된다.")
        rows, stats = collect(self.db, self.step)
        self.assertEqual(stats["articles"], 6)
        self.assertEqual(
            sorted((r["period"], r["value"]) for r in rows), [("2024-12", -2.8), ("2025-02", 4.2)]
        )
        points, _ = collect(self.db, dict(self.step, measure="point"))
        self.assertEqual([r["value"] for r in points], [-1.3])
        filtered, _ = collect(self.db, dict(self.step, years=[2024, 2024]))
        self.assertEqual([r["raw"] for r in filtered], ["2.8%"])

    def test_observed_level_and_missing_punctuation(self):
        self.article("2월 운임지수는 124.37(2021=100)로 전년 대비 1.7% 올랐다.")
        self.article("3월 운임지수는 125632021년100으로 집계됐다.")
        rows, _ = collect(self.db, dict(term="운임지수", measure="level"))
        self.assertEqual([(r["value"], r["basis"]) for r in rows], [(124.37, "2021=100")])

    def test_selection_cannot_write_values_and_never_merges_bases(self):
        for line in (
            "1월 물동량은 전년 대비 7% 증가했다.",
            "2월 물동량은 전년 대비 8% 늘었다.",
            "2월 물동량은 전월 대비 6% 증가했다.",
            "3월 물동량은 전년 대비 4% 증가했다.",
            "3월 물동량은 전년 대비 1% 증가했다.",
        ):
            self.article(line)
        rows, _ = collect(self.db, self.step)

        def choose(step, options):
            raw = dict(metric="물동량", ids=list(range(1, len(options) + 1)), value=9000)
            return series(json.dumps(raw), options, step)

        selected, note = choose(self.step, rows)
        self.assertEqual([r["value"] for r in selected], [7, 8])
        self.assertIn("제외", note)
        with self.assertRaises(ValueError):
            series('{"ids":[99],"metric":"물동량"}', rows, self.step)
        with self.assertRaises(ValueError):
            series('{"ids":[1],"metric":"항만"}', rows, self.step)
        self.assertEqual(series('{"ids":[],"metric":""}', rows, self.step)[0], [])

    def test_selection_precedes_freezing_and_is_reused_for_rendering(self):
        self.article("1월 물동량이 전년 대비 1% 상승했다.")
        self.article("2월 물동량이 전년 대비 2% 줄었다.")
        rows, _ = collect(self.db, self.step)
        self.assertEqual(len(rows), 2)
        question = "물동량 전년 대비 변화"
        with (
            patch("tools.query.Query.fetch", return_value=rows),
            patch("generation.dataset.complete") as model,
        ):
            model.return_value = json.dumps(dict(metric="물동량", ids=[1]))
            case = freeze(question, [self.step])
            gold = next(iter(case["evidence"].values()))
            self.assertEqual(len(gold), 1)
            self.assertEqual(gold[0]["metric"], "물동량")
            model.reset_mock()
            select = value_selector(question, model, {})
            self.assertEqual(select(self.step, rows)[0], gold)
            self.assertEqual(select(self.step, rows)[0], gold)
            model.assert_called_once()
            model.return_value = json.dumps(dict(metric="물동량", ids=[]))
            with self.assertRaises(ValueError):
                freeze(question, [self.step])

    def test_missing_period_is_not_a_trend(self):
        def reader(name, args):
            rows, stats = collect(self.db, args)
            return dict(rows=rows, source="fixture", asof="2025-01-01", observation_stats=stats)

        def pick(step, rows):
            return series(
                json.dumps(dict(metric=step["term"], ids=list(range(1, len(rows) + 1)))), rows, step
            )

        for line, state in [
            ("물동량이 1% 상승했다.", "partial"),
            ("1월 물동량이 전년 대비 1% 상승했다.", "partial"),
            ("2월 물동량이 전년 대비 2% 줄었다.", "complete"),
        ]:
            self.article(line)
            result, output = run([self.step], reader, select_values=pick)
            self.assertEqual(result["state"], state)
            self.assertEqual(output["result_complete"], state == "complete")
        self.assertEqual([r["value"] for r in output["rows"]], [1, -2])
        self.assertEqual(result["blocks"][1]["keys"], ["period", "value"])
        self.assertEqual(len(result["blocks"][2]["rowLinks"]), 2)
