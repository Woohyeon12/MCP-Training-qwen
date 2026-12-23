"""Regression checks with unrelated subjects, values and dates. No external model calls."""

import json
import unittest

from core.executor import dispatch
from serving.citations import (
    compare_facts,
    contrast_topics,
    focus_evidence,
    proposals,
    summarize,
    supporting_documents,
)
from serving.constraints import absolute_turn, bind_arguments, check_requirements
from serving.indicators import point_reports
from serving.research import conjunctive_terms
from serving.scope import Intent, rank_size
from serving.verify import record_issues


class ExecutionConstraints(unittest.TestCase):
    def test_search_terms_are_lossless(self):
        query = {"steps": [dict(op="news_counts", term=["철도"], exclude="화물")]}
        req = Intent("제목에 철도가 들어가고 화물은 빠진 뉴스")
        step = bind_arguments(req, query, None)["steps"][0]
        self.assertEqual((step["term"], step["exclude"]), ("철도", ["화물"]))
        self.assertEqual(
            conjunctive_terms("해상 운송 관련 자료를 비교해 줘", "해상 운송"), ["해상", "운송"]
        )
        self.assertEqual(conjunctive_terms("‘해상 운송’ 특허만 요약", "해상 운송"), [])
        self.assertEqual(conjunctive_terms("제목에 해상 운송 포함", "해상 운송"), [])

    def test_number_units_and_exclusions(self):
        for phrase, cmp, value in [
            ("2만 건 이상", "ge", 20000),
            ("1,150건을 넘는 해", "gt", 1150),
            ("네 천 건 미만인 해는 제외", "ge", 4000),
            ("3백 개 이하", "le", 300),
        ]:
            with self.subTest(phrase=phrase):
                f = Intent(phrase).limit_filter
                self.assertEqual((f["cmp"], f["value"]), (cmp, value))
        self.assertEqual(rank_size("이익이 높은 업체 네 곳"), 4)
        self.assertEqual(rank_size("두 곳 중 매출이 더 작은 회사"), 1)
        self.assertIsNone(rank_size("가장 최근 세 건"))

    def test_period_binding_does_not_modify_input_or_overwrite_conflicts(self):
        intent = Intent("2018년 제지업 매출 상위 4개 회사의 출원 수")
        raw = {
            "steps": [
                {"op": "business", "sector": "제지업", "metrics": ["sales"]},
                {"op": "rank", "from": "1", "key": "sales", "k": "4"},
                {"op": "filings", "from": 2, "years": [2016, 2016]},
            ]
        }
        fixed = bind_arguments(intent, raw, None)["steps"]
        self.assertNotIn("years", raw["steps"][0])
        self.assertEqual(fixed[0]["years"], [2018, 2018])
        self.assertEqual(fixed[1]["k"], 4)
        self.assertEqual(fixed[2]["years"], [2016, 2016])
        with self.assertRaisesRegex(ValueError, "기간"):
            check_requirements(intent, fixed)

    def test_no_implicit_peak_period_for_latest(self):
        intent = Intent("봄철 기온 관련 최신 기사 두 건")
        with self.assertRaisesRegex(ValueError, "순위"):
            check_requirements(
                intent,
                [{"op": "news_counts"}, {"op": "rank", "key": "count"}, {"op": "news", "from": 2}],
            )
        check_requirements(intent, [{"op": "news", "term": "봄철 기온", "limit": 2}])

    def test_comparison_table_keeps_explicit_differences(self):
        steps = [
            {"op": "business", "names": ["A", "B"], "metrics": ["sales", "rnd"]},
            {"op": "gap", "from": 1},
        ]
        simple = Intent("A와 B의 매출과 연구개발비를 표로 비교해 줘")
        diff = Intent("A와 B의 매출 차이도 표로 알려줘")
        self.assertEqual(bind_arguments(simple, {"steps": steps}, None)["steps"], steps[:1])
        self.assertEqual(bind_arguments(diff, {"steps": steps}, None)["steps"], steps)

    def test_no_extra_documents_in_a_numeric_comparison(self):
        query = "가, 나의 특허 출원 차이가 가장 작은 해"
        nodes = [{"op": "filings"}, {"op": "gap", "from": 1}, {"op": "rank", "key": "gap", "from": 2}]
        check_requirements(Intent(query), nodes)
        nodes.append({"op": "news", "from": 3, "term": "공장"})
        with self.assertRaisesRegex(ValueError, "기사"):
            check_requirements(Intent(query), nodes)
        check_requirements(Intent(query + "의 공장 관련 기사"), nodes)

    def test_keep_related_patent_id(self):
        def read(step, inputs):
            self.assertEqual(step, {"op": "related", "number": "1120141234567", "limit": 2})
            return [{"cn": "abc"}]

        s = {"op": "related", "from": 1, "limit": 2}
        result = dispatch(s, {1: [{"number": "1120141234567"}]}, read)
        self.assertEqual(result, [{"cn": "abc"}])
        self.assertNotIn("number", s)
        with self.assertRaises(ValueError):
            dispatch(s, {1: [{"number": "1120141234567"}, {"number": "1120141234568"}]}, read)

    def test_followup_inherits_scope_without_clobbering_new_term(self):
        prev = {"news_filter": {"term": "배양육", "field": "title", "exclude": ["축제"]}}
        req = Intent("그중 가장 많은 달의 기사 한 건")
        obj = {
            "steps": [
                {"op": "previous"},
                {"op": "rank", "key": "count", "from": 1},
                {"op": "news", "from": 2, "limit": 1},
            ]
        }
        bound = bind_arguments(req, obj, prev)["steps"]
        self.assertEqual(bound[-1]["term"], "배양육")
        self.assertEqual(bound[-1]["exclude"], ["축제"])
        check_requirements(req, bound, prev)
        bound[-1]["term"] = "관광"
        with self.assertRaisesRegex(ValueError, "기존"):
            check_requirements(req, bound, prev)

    def test_citations_cannot_pool_numbers(self):
        records = [
            {"title": "설비 시험", "text": "시험에서 8 밀리 초 지연이 나타났다."},
            {"title": "설비 시험", "text": "8월에 지연이 나타났다."},
        ]
        self.assertEqual(
            supporting_documents("설비 시험에서 8밀리초 지연이 나타났다.", records), records[:1]
        )
        item = {"text": "8월 " + "실험에 앞서 준비했다. " * 19 + "8 밀리초 지연이 나타났다."}
        focus_evidence("8밀리초 지연이 나타났다.", [item])
        self.assertIn("8 밀리초", item["cited_excerpt"])
        items = [{"title": "운송량 현황", "text": f"운송량은 {n}% 증가했다."} for n in (6, 13)]
        self.assertEqual(supporting_documents("운송량은 13% 증가했다.", items), [items[1]])
        support = items + [{"title": "대체항로 시험", "text": "선박이 대체항로를 시험했다."}]
        self.assertEqual(
            supporting_documents("운송량은 13% 증가했으며 대체항로를 시험했다.", support), support[1:]
        )
        self.assertEqual(
            supporting_documents("운송량은 7% 증가했으며 대체항로를 시험했다.", support), []
        )
        self.assertTrue(point_reports("지표가 드러난 기사 일자와 수치를 제시"))
        self.assertFalse(point_reports("월별 추이와 기사 일자"))

    def test_relative_and_absolute_recall(self):
        self.assertEqual(absolute_turn("세 번째로 물었던 내용"), 3)
        self.assertEqual(absolute_turn("내가 첫 질문으로 쓴 내용"), 1)
        self.assertIsNone(absolute_turn("가장 최근 두 번째 질문"))
        self.assertIsNone(absolute_turn("두 번째 논문을 보여줘"))

    def test_wrong_company_and_date_cannot_pass(self):
        plan = [{"op": "companies"}, {"op": "patents", "from": 1, "years": [2011, 2011]}]
        rows = {1: [{"code": "A"}], 2: [{"code": "B", "date": "2012-04-01"}]}
        self.assertEqual(len(list(record_issues(plan, rows))), 2)

    def test_multi_source_claims_have_independent_references(self):
        def group(label, titles):
            rows = [
                dict(
                    uid=title,
                    title=title,
                    body=title
                    + " 측정 결과를 공개했다. 현장 조사에 참여한 연구진이 추가 자료를 제공했다.",
                )
                for title in titles
            ]
            return dict(label=label, source="news", terms=[], rows=rows)

        groups = [group("동부", ["한파 관측", "강풍 예보"]), group("서부", ["일조량 변화"])]

        def generate(messages, budget):
            req = json.loads(messages[1]["content"])
            if "groups" in req:
                self.assertEqual(set(req["groups"]), {"동부", "서부"})
                return json.dumps(dict(conclusion="한파 관측과 일조량 변화가 각 자료의 주제다."))
            self.assertEqual(len(req["evidence"]), 3)
            self.assertTrue(all(len(rows) == 1 for rows in req["evidence"].values()))
            return json.dumps(
                dict(
                    g1="한파 관측 정보를 제공했다.",
                    g2="강풍 예보 결과를 공개했다.",
                    g3="일조량 변화를 측정했다.",
                )
            )

        result, cited, issues = summarize("두 지역 기사 차이를 비교해 줘", groups, generate)
        self.assertFalse(issues)
        self.assertIn("제공했다. [1]", result[0]["value"])
        self.assertIn("공개했다. [2]", result[0]["value"])
        self.assertNotIn("[3]", result[0]["value"])
        self.assertIn("[3]", result[1]["value"])

    def test_conclusion_retry_does_not_lose_or_rewrite_verified_evidence(self):
        groups = {
            "g1": [dict(group="현장", title="해수면 측정", text="해수면 변동 분석")],
            "g2": [dict(group="실험", title="유량 변화", text="유량 변화 시험")],
        }
        facts = {"g1": "해수면 변동을 분석했다.", "g2": "유량 변화를 시험했다."}
        raw = json.dumps({**facts, "conclusion": "출처 미상의 19% 상승을 확인했다."})

        def rewrite(prompt, budget):
            self.assertNotIn("19%", str(prompt))
            return json.dumps({"conclusion": "해수면 변동과 유량 변화가 각 자료의 주제다."})

        retry = compare_facts(facts, "자료 비교", groups, rewrite)
        self.assertEqual(retry["g1"], facts["g1"])
        self.assertEqual(retry["g2"], facts["g2"])
        self.assertIn("conclusion", retry)
        self.assertEqual(compare_facts(facts, "자료 비교", groups, lambda *a: raw), facts)

    def test_contrast_retains_verbatim_source_and_rejects_swaps(self):
        docs = {
            "g1": [dict(group="관측", id=1, title="해양", text="해수면 변동 분석")],
            "g2": [dict(group="실험", id=2, title="유량", text="유량 변화 시험")],
        }
        facts = {"g1": "해수면 변동을 분석했다.", "g2": "유량 변화를 시험했다."}

        def compare(left, right):
            return contrast_topics(
                "자료 비교", facts, docs, lambda *a: json.dumps(dict(s1=left, s2=right))
            )

        self.assertIn("「해수면 변동」 [1]", compare("해수면 변동", "유량 변화")["value"])
        self.assertIsNone(compare("유량 변화", "해수면 변동"))
        self.assertIsNone(compare("해수면 변동 10%", "유량 변화"))

    def test_proposals_require_distinct_slots_and_source_matches(self):
        source = [dict(group="관측", id=7, title="해수면", text="해수면 변동 조사와 수온 측정")]
        replies = iter(
            [{}, {"idea_2": "수온 측정 장치를 연구할까?", "idea_1": "해수면 변동을 추적할까?"}]
        )

        def write(prompt, budget):
            self.assertEqual(len(json.loads(prompt[1]["content"])["output"]), 2)
            return json.dumps(next(replies))

        output = proposals("두 가지", 2, [], source, write)
        self.assertEqual(output[0]["value"].count("[7]"), 2)
        for second in (
            "해수면 변동을 추적할까?",
            "대기 오염을 확인할까?",
            "수온 120도 상승을 확인할까?",
        ):
            with self.assertRaises(ValueError):
                proposals(
                    "두 가지",
                    2,
                    [],
                    source,
                    lambda *a: json.dumps(dict(idea_1="해수면 변동을 추적할까?", idea_2=second)),
                )
