"""Offline tests. Invented names, dates and rows only. No GPU or server required."""

import json
import sqlite3
import unittest

from core.schema import validate
from serving import brief as live_brief
from serving import citations as live_evidence
from serving.research import Research, Subject, resolve
from serving.scope import Intent, comparison_windows
from serving.verify import record_issues, validate_plan
from tools.store import check, matching_passage, paper_matches, period_sample


def model(prompt, budget):
    payload = json.loads(prompt[1]["content"])
    return json.dumps(
        {k: "풍력 발전기의 내구성을 검사하는 방안을 다뤘습니다." for k in payload["output"]}
    )


def execute(question, brief, reader, writer=model):
    counts = dict(rag_calls=0, cache_hits=0, calculation_count=0)
    return Research(question, brief, reader, writer, counts).run()[0]


def data(rows):
    return dict(rows=rows, source="test", asof="fixture", matched=len(rows))


class Conditions(unittest.TestCase):
    def test_compare_contents_separately_from_counts_and_dialogue(self):
        self.assertTrue(live_brief.eligible(Intent("해솔과 별빛 뉴스 차이 요약해서 보고서 써 줘")))
        self.assertFalse(live_brief.eligible(Intent("광학 기업별 뉴스 매출 보고서 작성")))
        for q in (
            "해솔과 별빛 논문비교",
            "해솔과 별빛 뉴스 비교",
            "해솔 특허는 별빛과 뭐가 다른 거야?",
            "해솔 논문이 다루는 주제는 별빛과 다른게뭐지",
            "빛과 소리 관련 기사 3건씩 비교",
        ):
            self.assertTrue(live_brief.eligible(Intent(q)), q)
        for q in (
            "해솔과 별빛 뉴스 건수 비교",
            "해솔과 별빛 논문 수 비교",
            "특허 출원 수 차이",
            "해솔과 별빛 연도별 기사 수 비교",
            "직전 논문 비교가 실패한 이유",
            "논문 피인용 순위",
        ):
            self.assertFalse(live_brief.eligible(Intent(q)), q)

    def test_reference_is_not_a_search_year(self):
        for spelling in ("년", "년도"):
            q = "2015" + spelling + " 기준으로 앞뒤의 풍력 기사 내용 비교"
            self.assertEqual(comparison_windows(q), ((2014, 2014), (2016, 2016)))
        self.assertEqual(
            comparison_windows("2011~2012년과 2014~2015년 비교"), ((2011, 2012), (2014, 2015))
        )

    def test_split_plan_and_year_coverage(self):
        q = "2015년 앞뒤의 풍력 기사 내용 비교"
        reads = [dict(op="news", term="풍력", field="title", years=[y, y]) for y in (2014, 2016)]
        validate_plan(q, reads + [{"op": "summary", "from": [1, 2], "target": "articles"}], None)
        with self.assertRaises(ValueError):
            validate_plan(q, reads[:1] + [{"op": "summary", "from": 1, "target": "articles"}], None)

    def test_count_route_and_unsupported_topics(self):
        self.assertFalse(live_brief.eligible(Intent("풍력 논문 몇 편이지?")))
        self.assertFalse(live_brief.eligible(Intent("하늘조선 매출과 뉴스 요약")))
        with self.assertRaises(ValueError):
            live_brief.parse(
                "풍력 기사 요약", json.dumps(dict(mode="review", sources=["news"], terms=["조선"]))
            )

    def test_alias_is_not_chosen_by_model_guess(self):
        firms = [
            dict(company=n, code=str(i), sector="항공", business="수리")
            for i, n in enumerate(("가람운송", "가람운수", "별빛물류"))
        ]
        mentions = (("가운", "가람운송"), ("별빛물류", "별빛물류"))
        with self.assertRaises(ValueError):
            resolve(mentions, firms, lambda *args: None)
        targets = resolve(mentions, firms, lambda *args: "가람운수")
        self.assertEqual(targets[0], Subject("가운", "가람운수", "1"))

    def test_cross_type_summary_rejected(self):
        with self.assertRaises(ValueError):
            validate(
                {
                    "steps": [
                        {"op": "patents", "term": "광학"},
                        {"op": "summary", "from": 1, "target": "papers"},
                    ]
                }
            )

    def test_multiple_parents_do_not_cover_another_company(self):
        steps = [
            dict(op="companies"),
            dict(op="news"),
            {"op": "patents", "from": [1, 2], "codes": ["123456"]},
        ]
        self.assertTrue(list(record_issues(steps, {3: [dict(code="999999")]})))
        self.assertFalse(list(record_issues(steps, {3: [dict(code="123456")]})))


class LocalDocuments(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)

    def test_paper_terms_cross_columns_not_rows(self):
        self.db.execute("CREATE TABLE papers(cn,title,keyword,abstract)")
        self.db.executemany(
            "INSERT INTO papers VALUES (?,?,?,?)",
            [(1, "무선 통신", "", "광학 실험"), (2, "무선", "", "다른 실험"), (3, "광학", "", "이론")],
        )
        args = dict(term="광학", also=["무선"], field="text")
        check("papers", args)
        clauses, values, label, bound = paper_matches(args)
        sql = "SELECT cn" + label + " FROM papers p WHERE " + " AND ".join(clauses)
        rows = self.db.execute(sql, [*bound, *values]).fetchall()
        self.assertEqual([r["cn"] for r in rows], [1])
        self.assertIn("초록", rows[0]["basis"])
        self.assertIn("제목", rows[0]["basis"])

    def test_sampling_keeps_both_counts_and_separates_periods(self):
        self.db.execute("CREATE TABLE news(uid,date,title,media,url,body,origin)")
        for i in range(9):
            self.db.execute(
                "INSERT INTO news(uid,date,title) VALUES (?,?,?)", (i, f"2012-0{i // 2 + 1}-01", "풍력")
            )
        extra = {}
        sample = period_sample(self.db, " WHERE title=?", ["풍력"], 2, extra)
        self.assertEqual(extra, dict(matched=9, unique_titles=5))
        self.assertEqual([v["date"] for v in sample], ["2012-05-01", "2012-01-01"])

    def test_focus_can_pass_the_first_page(self):
        passage = matching_passage(
            "빛항공 " + "가" * 2500 + "빛항공 부품 납품 현황", ["빛항공", "부품", "납품"]
        )
        self.assertIn("빛항공 부품 납품", passage)
        self.assertLessEqual(len(passage), 550)


class Evidence(unittest.TestCase):
    def test_retry_preserves_foreign_evidence_and_rejects_unrelated_translation(self):
        group = dict(
            source="papers",
            label="자료",
            terms=["시스템"],
            rows=[
                dict(
                    cn="id",
                    title="제어 시스템의 응답",
                    abstract="The study evaluates the response of a distributed controller.",
                )
            ],
        )
        calls = []

        def write(prompt, budget):
            calls.append(prompt[1]["content"])
            self.assertNotIn("output", json.loads(calls[-1]))
            self.assertIn("초록을 읽고", prompt[0]["content"])
            if len(calls) == 1:
                return '{"g1":"잘못된 자료를 소개했다."}'
            self.assertIn("g1에 원문과 일치", prompt[0]["content"])
            return '{"g1":"제어 시스템의 응답을 평가했다 (controller)."}'

        _, cited, errors = live_evidence.summarize("시스템 논문 요약", [group], write)
        self.assertEqual(errors, [])
        self.assertEqual(calls, [calls[0], calls[0]])
        self.assertEqual([doc["id"] for doc in cited], [1])
        _, cited, errors = live_evidence.summarize(
            "시스템 논문 요약", [group], lambda *a: '{"g1":"잘못된 자료를 소개했다."}'
        )
        self.assertFalse(cited)
        self.assertTrue(errors)
        _, cited, errors = live_evidence.summarize(
            "제어 시스템 논문 요약", [group], lambda *a: '{"g1":"제어 시스템 논문 요약"}'
        )
        self.assertFalse(cited)
        self.assertTrue(errors)

    def test_one_abstract_does_not_support_a_representative_trend(self):
        q = "가람과 별빛 논문비교"
        brief = live_brief.Brief(
            ("papers",), (("가람", "가람"), ("별빛", "별빛")), (), ((),), False, False
        )

        def reader(tool, args):
            if tool == "companies":
                return data([dict(company="가람", code="1"), dict(company="별빛", code="2")])
            self.assertEqual(args["field"], "affiliation")
            return data(
                [
                    dict(
                        cn=args["term"],
                        title="풍력 발전기",
                        year=2020,
                        abstract="풍력 발전기의 내구성을 검사하는 방안을 다뤘습니다. 장기 운전 실증 연구의 결과입니다.",
                    ),
                    dict(cn=args["term"] + "2", title="고압 회로", year=2018, abstract=""),
                ]
            )

        def write(prompt, budget):
            request = json.loads(prompt[1]["content"])
            self.assertEqual(set(request["output"]), {"g1", "g2"})
            self.assertNotIn("고압 회로", str(request))
            return model(prompt, budget)

        r = execute(q, brief, reader, write)
        self.assertEqual(r["state"], "complete", r["note"])
        self.assertEqual(len(r["validation"]["cited_groups"]), 2)
        comparison = next(b for b in r["blocks"] if b["title"].startswith("인용한 문서 사례 비교"))
        self.assertEqual(len(comparison["rows"]), 2)
        self.assertNotIn("고압 회로", str(comparison))
        self.assertIn(
            "고압 회로", next(b["value"] for b in r["blocks"] if b["title"] == "논문 근거 범위")
        )
        self.assertNotIn("표본에서 확인한 내용과 해석", [b["title"] for b in r["blocks"]])

    def test_exact_prompt_shape_and_document_binding(self):
        docs = [
            dict(title="운항 안전", text="선박용 광학 센서 점검", group="해운"),
            dict(title="해운 시황", text="항로 운임 상승", group="해운"),
        ]
        messages = live_evidence.writing_request("해운 기사 요약", {"g1": docs})
        self.assertNotIn('"g2"', messages[0]["content"])
        self.assertEqual(live_evidence.supporting_documents("광학 센서를 점검했다.", docs), docs[:1])
        self.assertFalse(live_evidence.supporting_documents("상세한 기술을 소개했다.", docs))

    def test_dates_belong_only_to_their_group(self):
        groups = {
            "g1": [dict(title="풍력", text="실증 연구", date="2014-12-01")],
            "g2": [dict(title="풍력", text="후속 연구", date="2016-01-01")],
        }
        values = dict(
            g1="2014년 실증 연구를 소개했다.",
            g2="2016년 후속 연구를 다뤘다.",
            conclusion="실증 연구의 후속 성과 확인이 필요하다.",
        )
        live_evidence.validate(json.dumps(values), groups)
        for wrong in (
            "2016년 착수한 실증 연구다.",
            "실증 연구에서 설치량이 55% 증가했다.",
            "실증 연구에서 X89를 시험했다.",
        ):
            with self.assertRaises(ValueError):
                live_evidence.validate(json.dumps(dict(values, g1=wrong)), groups)
        values.pop("g2")
        with self.assertRaises(ValueError):
            live_evidence.validate(json.dumps(values), groups)

    def test_foreign_sources_remain_visible_even_without_matching_words(self):
        docs = [
            dict(title="Wind power", text="Generator maintenance"),
            dict(title="해상 풍력 발전", text="Control systems"),
        ]
        self.assertEqual(live_evidence.translation_sources(docs), docs[:1])

    def test_derived_terms_come_from_observations(self):
        rows = [dict(title="XYZ3와 XYZ 규격 발표", body="제품의 규격을 비교했다.")]

        def emit(*args):
            return '{"terms":["XYZ3","ABC","발표내용"]}'

        self.assertEqual(live_evidence.grounded_terms("새 규격", rows, emit), ["XYZ3", "XYZ"])
        rows[0]["title"] = "XYZ3 규격 발표"
        self.assertEqual(live_evidence.grounded_terms("새 규격", rows, emit), ["XYZ3"])

    def test_missing_group_does_not_stop_the_next_lookup(self):
        q = "풍력 논문과 뉴스 요약"
        brief = live_brief.Brief(("papers", "news"), (), ("풍력",), ((),), False, False)
        article = dict(
            uid="a",
            date="2012-02-01",
            title="풍력 발전기",
            body="풍력 발전기의 내구성을 검사하는 방안을 다뤘습니다. 장기 운전 실증 연구의 결과입니다.",
        )
        a = execute(q, brief, lambda tool, args: data([] if tool == "papers" else [article]))
        self.assertEqual([r["tool"] for r in a["trace"]], ["papers", "news"])
        self.assertEqual(a["state"], "partial")
        self.assertFalse(a["validation"]["satisfied"])
        self.assertEqual(a["validation"]["cited_groups"], ["풍력 · 뉴스"])
        self.assertIn("논문", a["note"])

    def test_nonempty_metadata_only_cannot_close_the_request(self):
        question = "풍력 기사 요약"
        brief = live_brief.Brief(("news",), (), ("풍력",), ((),), False, False)
        a = execute(question, brief, lambda *args: data([dict(uid="t", title="풍력", body="")]))
        self.assertEqual(a["state"], "partial")
        self.assertEqual(a["validation"]["citations"], [])

    def test_relation_requires_an_exact_quote_in_the_document(self):
        quote = "늘봄전자는 가람기술에 항공용 부품을 납품한다고 발표했다."
        group = dict(
            label="거래",
            terms=["가람기술", "부품", "납품"],
            rows=[dict(title="발표", body=quote, date="2012-01-01", uid="q")],
        )

        def match(raw):
            return live_evidence.relationship(
                "납품 업체",
                group,
                lambda *args: json.dumps({"matches": [dict(id=1, party="늘봄전자", quote=raw)]}),
            )

        self.assertEqual(len(match(quote)[1]), 1)
        self.assertEqual(match(quote.replace("항공용", "선박용"))[1], [])
        self.assertTrue(match(quote.replace("항공용", "선박용"))[2])

    def test_coverage_of_two_windows_uses_observed_dates(self):
        q = "2015년 앞뒤의 풍력 기사 내용 비교"
        brief = live_brief.Brief(("news",), (), ("풍력",), Intent(q).windows, False, False)

        def reader(tool, args):
            year = args["years"][0]
            d = dict(
                uid=str(year),
                date=f"{year}-12-01",
                title="풍력 발전기",
                body="풍력 발전기의 내구성을 검사하는 방안을 다뤘습니다. 장기 운전 실증 연구의 결과입니다.",
            )
            return data([d])

        a = execute(q, brief, reader)
        self.assertEqual(a["state"], "complete", a["note"])
        self.assertEqual(a["validation"]["required_groups"], a["validation"]["cited_groups"])
        self.assertEqual([c["date"][:4] for c in a["validation"]["citations"]], ["2014", "2016"])


if __name__ == "__main__":
    unittest.main()
