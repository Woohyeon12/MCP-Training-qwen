import json
import unittest

from serving.cache import REPORTS, ResultCache
from serving.context import TurnContext
from serving.engine import run
from serving.memory import remember
from serving.planner import check, propose
from serving.scope import Intent
from serving.summary import (
    _sentences,
    advice_messages,
    advice_report,
    advice_writer,
    article_digest,
    bind_digest,
    document_text,
    extract_articles,
    partial_articles,
)
from tools.store import news_page


class Safety(unittest.TestCase):
    def test_fused_news_sentences_stay_verbatim_and_document_local(self):
        lines = [f"부품사에서 신제품 {n}호의 현장 시험을 시작했습니다" for n in range(30)]
        doc = dict(uid="N", body="".join(lines), title="신제품 시험")
        self.assertEqual(_sentences(doc, "articles"), lines)
        _, source = article_digest('{"items":[{"id":1,"sentence":7}]}', [doc])
        self.assertEqual(source[0]["source"], lines[6])
        with self.assertRaises(ValueError):
            article_digest('{"items":[{"id":1,"sentence":31}]}', [doc])

    def test_other_articles_survive_invalid_sentence(self):
        docs = [
            dict(uid=str(i), title=name, body=name + " 공장이 생산 설비를 교체했습니다.")
            for i, name in enumerate(["북부지역", "남부지역"])
        ]
        raw = json.dumps(
            dict(
                items=[
                    dict(id=1, sentence=1, text="북부지역 공장이 설비를 교체했습니다."),
                    dict(id=2, sentence=7, text="남부지역 공장이 설비를 교체했습니다."),
                ]
            )
        )
        report = partial_articles([raw], docs)
        self.assertEqual(report["excerpts"], {1: docs[0]["body"]})
        self.assertNotIn("남부", report["text"])
        self.assertIn("미확인 기사 번호 2", report["partial"])

    def test_digest_excludes_unconfirmed_number_only_for_failed_document(self):
        one = "남부지역 공장이 생산 설비를 교체했습니다."
        two = "북부지역 가동률은 782로 집계됐습니다."
        docs = [dict(uid=n, body=b) for n, b in enumerate((one, two), 1)]
        selection = json.dumps({"items": [dict(id=i, sentence=1) for i in (1, 2)]})
        prompt, frozen = article_digest(selection, docs, "주요 사건을 요약해 줘")
        self.assertNotIn("782", prompt[1]["content"])
        self.assertEqual(frozen[1]["source"], two)
        raw = json.dumps(
            {"items": [dict(id=1, text=one), dict(id=2, text="북부지역 가동률이 78.2%였다.")]}
        )
        kept = bind_digest(raw, frozen, partial=True)
        self.assertEqual(partial_articles([kept], docs)["excerpts"], {1: one})
        with self.assertRaises(ValueError):
            document_text(kept, docs, "articles", "요약")

    def test_advice_is_separate_from_facts(self):
        self.assertTrue(Intent("가람전자가사업을어떻게해야좋을까").strategy)
        self.assertTrue(Intent("다온의 성장 전략을 제안해 줘").strategy)
        self.assertFalse(Intent("가람전자 사업 전략을 보도한 기사를 요약해 줘").strategy)
        self.assertFalse(Intent("논문과 뉴스로 제품 개발 방향을 제안해 줘").strategy)
        doc = dict(
            uid="B", title="부품 개발", body="부품 제조사는 공장에 저온 공정 시범 설비를 설치했다."
        )
        _, proof = advice_messages("사업 방향을 제안해 줘", [doc])
        prompt, bound = advice_writer(
            "사업 방향을 제안해 줘", '{"source":8}', {8: (3, doc["body"]), 9: (4, "관련없는 자료")}
        )
        self.assertEqual(bound, {1: (3, doc["body"])})
        self.assertNotIn("관련없는 자료", prompt[1]["content"])
        with self.assertRaises(ValueError):
            advice_writer("전략", '{"source":null}', proof)
        item = dict(
            source=1,
            topic="저온 공정",
            action="저온 공정의 비용을 시험해 볼 수 있다.",
            test="기존 방식과 소비전력을 비교한다.",
        )

        def report(**changes):
            return advice_report(json.dumps(dict(items=[dict(item, **changes)])), proof)

        self.assertEqual(report()["excerpts"], {1: doc["body"]})
        self.assertIn("검증 방법", report()["text"])
        for changes in [
            dict(source=8),
            dict(source=True),
            dict(topic="초전도"),
            dict(test=""),
            dict(action="저온 공정"),
            dict(test="출시 여부를 본다."),
            dict(action="저온 공정 매출 35% 증가를 기준으로 생산량을 조정한다."),
        ]:
            with self.assertRaises(ValueError):
                report(**changes)

    def test_earlier_number_and_article_count_are_separate(self):
        question = "2021~2024년 가와 나의 특허 출원 격차가 12,500건 이상인 해 중 가장 작은 해를 골라, 그해 제목에 풍력이 나온 기사 3건을 요약해 줘"
        steps = [
            {"op": "companies", "names": ["가", "나"]},
            {"op": "filings", "from": 1, "years": [2021, 2024]},
            {"op": "gap", "from": 2},
            {"op": "filter", "from": 3, "key": "gap", "cmp": "ge", "value": 12500},
            {"op": "rank", "from": 4, "key": "gap", "k": 1, "order": "asc"},
            {"op": "news", "from": 5, "term": "풍력", "limit": 3, "field": "title"},
            {"op": "summary", "from": 6, "target": "articles"},
        ]
        self.assertEqual(check(question, dict(steps=steps), {}), steps)
        for index, change in (
            (3, dict(value=500)),
            (4, dict(order="desc")),
            (5, dict(limit=10)),
            (5, dict(field="all")),
        ):
            invalid = steps.copy()
            invalid[index] = dict(steps[index], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(question, dict(steps=invalid), {})

    def test_frozen_sentence_cannot_borrow_a_figure(self):
        proof = "연구소는 지난달 공개한 설계안을 적용해 생산 시설을 추가 가동했다."
        docs = [dict(uid="A", title="생산 시설", body=proof + " 생산량은 77% 늘었다.")]
        prompt, selected = article_digest('{"items":[{"id":1,"sentence":1}]}', docs)
        self.assertNotIn("77%", prompt[1]["content"])
        with self.assertRaises(ValueError):
            bind_digest('{"items":[{"id":1,"text":"77% 증가했다."}]}', selected)
        draft = bind_digest('{"items":[{"id":1,"text":"연구소가 시설을 추가 가동했다."}]}', selected)
        self.assertEqual(document_text(draft, docs, "articles", "기사 요약")["excerpts"][1], proof)
        self.assertEqual(extract_articles(['{"items":'], docs)["excerpts"][1], proof)

    def test_portal_punctuation_variants(self):
        a = dict(
            title="전력 수요…변화", date="2024-12-01", media="경제", body="관련 업계 전망입니다. " * 15
        )
        b = dict(a, title="전력 수요··· 변화", media="경제; 포털")
        c = dict(a, title="다음 기사", body="다른 기사입니다. " * 10)
        page, skipped = news_page([a, b, c], 2)
        self.assertEqual((page, skipped), ([a, c], 1))

    def test_old_handle_is_model_bound(self):
        store = ResultCache(max_bytes=512)
        v = dict(output=dict(result_complete=True, rows=[{"a": 1}]), arguments={}, tool="test")
        key = store.put("a", v)
        self.assertIsNone(store.get("b", key))
        store.get("a", key)["output"]["rows"].clear()
        self.assertEqual(store.get("a", key)["output"]["rows"], [{"a": 1}])
        self.assertIsNone(store.put("a", dict(v, arguments=dict(huge="x" * 600))))

    def test_multiple_tables_and_aggregation_after_display_limit(self):
        rows = [dict(year=y, count=y) for y in range(2000, 2210)]

        def reader(*_):
            return dict(rows=rows, source="test", asof="now")

        plan = [
            dict(op="paper_count", years=[2000, 2010]),
            {"op": "rank", "from": 1, "key": "count", "k": 1},
        ]
        frames = {}
        a, o = run(plan, reader, frames=frames)
        remember(a, o, frames, "test", plan, "")
        self.assertEqual(len(a["blocks"][0]["rows"]), 200)
        first = a["blocks"][0]["reportKey"]
        self.assertNotEqual(first, a["reportKey"])
        previous = REPORTS.get("test", first)["output"]
        self.assertEqual(len(previous["rows"]), 210)
        turns = TurnContext([], "test", selected=first)
        follow_up, _, _ = propose(
            "평균을 알려줘",
            {},
            None,
            "",
            lambda *_: '{"route":"stats","turn":0,"key":"count"}',
            {"router_calls": 0},
            turns=turns,
        )
        self.assertEqual(turns.choice.key, first)
        answer, out = run(follow_up, reader, turns.choice.table)
        self.assertEqual(answer["trace"], [])
        self.assertEqual(out["rows"][0]["n"], 210)
        self.assertEqual(out["rows"][0]["mean"], 2104.5)
        with self.assertRaises(ValueError):
            turns.resolve(dict(route="new", steps=follow_up), "다른 회사의 기술 요약")
        self.assertIsNone(turns.choice)

    def test_sample_is_kept_only_when_requested(self):
        papers = dict(op="papers", term="전력", field="all", limit=10)
        sample = [papers, {"op": "stats", "from": 1, "key": "citations"}]
        population = [papers, {"op": "rollup", "from": 1, "key": "citations"}]
        for question, wrong, correct in (
            ("전력 관련 논문 평균 피인용 수", sample, population),
            ("전력 관련 논문 최신 10편만 평균 피인용 수", population, sample),
        ):
            with self.subTest(question=question):
                replies = iter([wrong, correct])
                timing = {"router_calls": 0}
                plan, _, _ = propose(
                    question, {}, None, "", lambda *_: json.dumps(dict(steps=next(replies))), timing
                )
                self.assertEqual(timing["router_calls"], 2)
                self.assertEqual(plan, correct)
