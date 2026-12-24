"""Contract tests using invented entities and the normal live execution engine."""

import json
import unittest

from chat.tests.planner_fixture import plan
from core.planner import bind_summary
from core.schema import validate
from serving.business import relevant
from serving.engine import run, table
from serving.planner import check as check_proposal
from serving.planner import propose
from serving.synthesis import (
    Request,
    changes,
    collect,
    render,
    select_documents,
    validate_answer,
    wants_outlook,
    writer_input,
)
from serving.verify import validate_plan, verify_answer
from tools.business import MoneyChecks
from tools.store import check


class Synthesis(unittest.TestCase):
    def test_summary_uses_selected_inputs_for_any_document_or_table_pair(self):
        from itertools import combinations_with_replacement

        from serving.engine import structure

        for left, right in combinations_with_replacement(
            ("papers", "news", "patents", "business", "news_counts"), 2
        ):

            def source(kind, term):
                if kind == "business":
                    return dict(op=kind, names=[term], metrics=["sales"])
                return dict(op=kind, term=term)

            for hint in (None, "mixed", "synthesis"):
                last = {"op": "summary", "from": [2, 3]}
                if hint:
                    last["target"] = hint
                steps = [
                    dict(op="companies", names=["별빛"]),
                    source(left, "늘봄"),
                    source(right, "가람"),
                    last,
                ]
                bound = bind_summary(validate(dict(steps=steps)))
                self.assertEqual(bound[-1], {"op": "summary", "target": "synthesis", "from": [2, 3]})
                self.assertEqual(bound[:-1], steps[:-1])
                packet, refs, required = collect(
                    Request("비교", (), False),
                    bound,
                    {1: [dict(company="제외할 중간값")], 2: [dict(title="가")], 3: [dict(title="나")]},
                    structure(bound),
                    [],
                )
                self.assertNotIn("제외할 중간값", str(packet))
                self.assertEqual(required, {2, 3})
                self.assertEqual({r[0] for r in refs.values()}, required)

    def test_incremental_results_are_bounded_and_precede_generation(self):
        steps = [
            dict(op="papers", term="전지"),
            dict(op="news", term="전지"),
            {"op": "summary", "target": "synthesis", "from": [1, 2]},
        ]
        events = []

        def reader(op, args):
            key = "abstract" if op == "papers" else "body"
            rows = [dict(title=op + str(i), **{key: "긴본문" * 250}) for i in range(6)]
            return dict(rows=rows, source="test", asof="now")

        def write(*args):
            self.assertEqual([item["node"]["id"] for item in events], [1, 2])
            for event in events:
                block = event["blocks"][0]
                self.assertEqual(len(block["rows"]), 4)
                self.assertNotIn("긴본문", json.dumps(event, ensure_ascii=False))
                self.assertNotIn("reportKey", block)
            return [{"kind": "text", "value": "검증된 결과"}], dict(cited=2)

        answer, _ = run(steps, reader, synthesis=write, on_update=events.append)
        self.assertEqual([item["node"]["id"] for item in events], [1, 2, 3])
        self.assertEqual(answer["state"], "complete")
        self.assertEqual(len(answer["blocks"][1]["rows"]), 6)
        self.assertIn("긴본문", str(answer["blocks"][1]))

    def test_failed_branch_and_independent_read_stream_once_each(self):
        def reader(op, args):
            if op == "companies":
                raise ValueError("기업 미확인")
            return dict(rows=[dict(title="남은 자료")], source="test", asof="now")

        events = []
        steps = [
            dict(op="companies", names=["미확인"]),
            {"op": "filings", "from": 1},
            dict(op="news", term="전지"),
        ]
        answer, _ = run(steps, reader, on_update=events.append)
        self.assertEqual(answer["state"], "partial")
        self.assertEqual([event["node"]["status"] for event in events], ["중단", "선행 표 없음", "완료"])
        self.assertEqual(events[-1]["blocks"][0]["rows"], [["남은 자료"]])

    def test_relevance_selection_keeps_each_source_and_skips_invalid_shortlists(self):
        packet = dict(
            question="연구 개발 방향",
            results=[
                dict(
                    step=n,
                    operation={"op": op},
                    records=[{"id": j, "fields": {"title": str(j), "body": "비공개 본문"}} for j in ids],
                )
                for n, (op, ids) in enumerate(
                    [("papers", [1, 2, 3]), ("news", [4, 5, 6]), ("business", [7])], 1
                )
            ],
        )

        def choose(messages, budget):
            self.assertNotIn("비공개 본문", str(messages))
            return '{"ids":[2,4,6]}'

        chosen = select_documents(packet, choose)
        self.assertEqual(
            [[r["id"] for r in p["records"]] for p in chosen["results"]], [[2], [4, 6], [7]]
        )
        for ids in ([1, 2], [1, 4, 10], [True, 4], [1, 2, 3, 4], []):
            self.assertIs(select_documents(packet, lambda *_: json.dumps(dict(ids=ids))), packet)

    def test_missing_document_in_retry_is_not_accepted(self):
        steps = [
            dict(op="papers", term="늘봄", field="all"),
            dict(op="news", term="늘봄"),
            {"op": "summary", "from": [1, 2], "target": "mixed"},
        ]
        with self.assertRaisesRegex(ValueError, "patents"):
            check_proposal("늘봄 논문과 뉴스, 특허로 인사이트를 줘", dict(steps=steps), {})
        request = Request("기술을 설명해 줘", (), False)
        sources = {1: (1, {"title": "환경 연구"}, None), 2: (1, {"title": "CMOS 연구"}, None)}
        claim = dict(
            conclusion=dict(text="CMOS 연구", refs=["R1"]), observations=[dict(text="기술", refs=["R2"])]
        )
        with self.assertRaisesRegex(ValueError, "CMOS"):
            validate_answer(json.dumps(claim), request, sources, {1})

    def test_mixed_does_not_discard_a_third_source(self):
        q = "늘봄의 논문과 보도 기사를 특허와 종합해서 설명해줘"
        docs = [
            dict(op="companies", names=["늘봄"]),
            {"op": "patents", "from": 1},
            dict(op="papers", term="늘봄", field="all"),
            dict(op="news", term="늘봄"),
        ]
        bad = docs + [{"op": "summary", "target": "mixed", "from": [3, 4]}]
        corrected = docs + [{"op": "summary", "from": [2, 3, 4]}]
        responses = iter([bad, corrected])

        def model(prompt, budget):
            steps = next(responses)
            if steps == corrected:
                self.assertIn("patents", prompt[-1]["content"])
            return json.dumps(dict(steps=steps), ensure_ascii=False)

        m = {"router_calls": 0}
        chosen, _, original = propose(q, {}, None, "", model, m)
        self.assertEqual(m["router_calls"], 2)
        self.assertEqual(chosen, corrected)
        self.assertEqual(original, chosen)
        self.assertEqual(bad[-1]["from"], [3, 4])
        legacy = docs + [{"op": "summary", "target": "mixed", "from": [2, 3, 4]}]
        self.assertEqual(
            bind_summary(check_proposal(q, dict(steps=legacy), {})), bind_summary(corrected)
        )

    def test_finance_cannot_be_replaced_by_document_totals(self):
        q = "늘봄의 논문과 뉴스를 재무와 연결해 종합해 줘"
        docs = [dict(op="papers", term="늘봄", field="all"), dict(op="news", term="늘봄")]
        for last in ("synthesis", "mixed"):
            with self.assertRaisesRegex(ValueError, "재무"):
                check_proposal(
                    q, dict(steps=docs + [{"op": "summary", "target": last, "from": [1, 2]}]), {}
                )
        regular = docs + [{"op": "summary", "target": "mixed", "from": [1, 2]}]
        self.assertEqual(
            check_proposal("늘봄의 논문과 뉴스로 연구 목표를 제안해 줘", dict(steps=regular), {}),
            regular,
        )

    def test_observations_reference_all_three_sources(self):
        records = [{"abstract": "연구"}, {"body": "기사"}, {"title": "출원서"}]
        packet = dict(
            question="자료별 근거",
            requirements=["방향"],
            outlook=False,
            units={},
            results=[
                dict(
                    step=i,
                    status="완료",
                    total=1,
                    operation=dict(op=op),
                    records=[dict(id=i, fields=records[i - 1])],
                )
                for i, op in enumerate(("papers", "news", "patents"), 1)
            ],
        )
        sources = {i: (i, row, None) for i, row in enumerate(records, 1)}
        writing, shown = writer_input(packet, sources, {1, 2, 3})
        obs = writing["format"]["observations"]
        self.assertEqual([o["refs"] for o in obs], [["R1"], ["R2"], ["R3"]])
        trial = dict(conclusion=dict(text="대조", refs=["R1"]), observations=obs[:2])
        with self.assertRaisesRegex(ValueError, "R3"):
            validate_answer(json.dumps(trial), Request("질문", (), False), shown, {1, 2, 3})

    def test_step_mode(self):
        for q in [
            "푸른 기사의 제목 3개만",
            "푸른의 매출 추이",
            "기사를 각각 요약해줘",
            "전망 빼고 수치만",
            "재무 표와 논문 목록을 순서대로 보여줘",
        ]:
            self.assertFalse(wants_outlook(q), q)
        self.assertFalse(wants_outlook("전망은 빼고 목록만 보여줘"))
        self.assertFalse(wants_outlook("산업 전망 관련 뉴스 목록"))
        self.assertFalse(wants_outlook("‘시장 전망’이 들어간 뉴스 3건"))
        self.assertTrue(wants_outlook("기사를 각각 요약한 뒤 전망을 알려줘"))
        self.assertFalse(relevant("뉴스에서 매출 증가율을 찾아줘", None))
        self.assertTrue(relevant("늘봄의 영업이익을 조사하고 기사 본문을 근거로 판단해줘", None))

    def test_model_determined_synthesis(self):
        question = "이 결과가 내 기획에 어떤 도움이 될까"
        steps = [
            {"op": "previous"},
            {"op": "filter", "from": 1, "key": "count", "cmp": "gt", "value": 2},
            {"op": "summary", "from": [1, 2], "target": "synthesis"},
        ]
        req = Request.from_plan(question, steps)
        self.assertEqual(req.requirements, (question,))
        self.assertFalse(req.outlook)
        self.assertIsNone(Request.from_plan(question, [{"op": "answer"}]))
        selected = validate({"steps": steps[:-1] + [dict(steps[-1], **{"from": [2]})]})
        from serving.engine import structure

        plan = structure(selected)
        packet, sources, required = collect(
            req, selected, {1: [{"count": 999}], 2: [{"count": 4}]}, plan, []
        )
        self.assertEqual([r["step"] for r in packet["results"]], [2])
        self.assertEqual(required, {2})
        self.assertNotIn("999", str(sources))
        with self.assertRaisesRegex(ValueError, "2단계"):
            collect(req, selected, {1: [{"count": 999}]}, plan, [])
        for refs in ([], [1, 1], [2, 3], [0], [True], [-1]):
            with self.assertRaises(ValueError):
                validate({"steps": steps[:-1] + [dict(steps[-1], **{"from": refs})]})

    def test_independent_terms_do_not_need_a_company_gap(self):
        q = "풍력과 수력 각각의 연도별 뉴스 건수를 비교해 줘"
        raw = [dict(op="news_counts", term=t, by="year") for t in ("풍력", "수력")]
        with self.assertRaises(ValueError):
            check_proposal(q, dict(steps=raw + [{"op": "gap", "from": 1}]), {})
        invalid = raw + [{"op": "gap", "from": 1, "right": 2}]
        replies = iter([invalid, raw])
        timing = {"router_calls": 0}
        steps, _, original = propose(
            q, {}, None, "", lambda *_: json.dumps(dict(steps=next(replies))), timing
        )
        self.assertEqual(timing["router_calls"], 2)
        self.assertEqual(original, raw)
        validate_plan(q, steps, None)
        self.assertEqual(
            [(s["term"], s["op"]) for s in steps], [("풍력", "news_counts"), ("수력", "news_counts")]
        )

    def test_source_codes_and_requested_outlook(self):
        req = Request("가격 변화를 보고 전망을 알려줘", (), True)
        seen = {
            1: (1, {"year": 2022}, None),
            4: (2, dict(date="2024-01-02", excerpt="수요가 늘었다."), None),
        }
        obj = dict(
            conclusion=dict(text="변동이 관찰됐다.", refs=["R1"]),
            evidence=dict(text="2024 년 보도에서 수요가 늘었다.", refs=["R4"]),
        )
        with self.assertRaises(ValueError):
            validate_answer(json.dumps(obj), req, seen, {1, 2})
        obj["outlook"] = dict(text="수요가 유지되면 상승할 수 있다.", refs=["R4"])
        _, observations, _, used = validate_answer(json.dumps(obj), req, seen, {1, 2})
        self.assertIn("2024년", observations[0])
        self.assertEqual(used, [1, 4])
        obj["evidence"]["refs"] = ["R2"]
        with self.assertRaises(ValueError):
            validate_answer(json.dumps(obj), req, seen, {1, 2})

    def test_business_and_documents(self):
        q = "늘봄의 매출 추이에 따른 전망을 기사에서 어떻게 다루나"
        self.assertTrue(relevant(q, None))
        company = dict(op="business", names=["늘봄"], metrics=["sales"], series="statement")
        news = {"op": "news", "from": 1}
        summary = {"op": "summary", "from": [1, 2], "target": "synthesis"}
        steps = plan(
            q,
            dict(steps=[company, news, summary], outlook=True),
            rejected=dict(steps=[dict(company, metrics=["news_total"]), news, summary]),
        )
        request = Request.from_plan(q, steps, outlook=True)
        self.assertEqual(steps[0]["metrics"], ["sales"])
        self.assertEqual(steps[-1]["from"], [1, 2])
        self.assertEqual(steps[1]["op"], "news")
        validate_plan(q, steps, None)
        with self.assertRaises(ValueError):
            validate_plan(
                q,
                [dict(op="companies", names=["늘봄"]), dict(op="news", term="늘봄"), summary],
                None,
            )

        def reader(op, args):
            if op == "business":
                self.assertEqual(args["series"], "statement")
                rows = [
                    dict(
                        code="000001",
                        company="늘봄",
                        year=y,
                        statement_year=2023,
                        size_code="1",
                        sales=n,
                        raw_sales="REJECTED",
                        business_number="PRIVATE",
                    )
                    for y, n in ((2022, 80), (2023, 100))
                ]
            else:
                self.assertEqual(op, "business_documents")
                self.assertEqual(args["focus"], ["매출"])
                self.assertNotIn("years", args)
                rows = [
                    dict(uid="1", title="수요 개선", body="수요 증가가 관측됐다.", date="2024-08-01")
                ]
            return dict(rows=rows, source="test", asof="2024")

        def generate(prompt, _):
            body = prompt[1]["content"]
            packet = json.loads(body)
            self.assertIn("수요 증가", body)
            self.assertEqual(packet["question"], q)
            self.assertNotIn("REJECTED", body)
            self.assertNotIn("PRIVATE", body)
            self.assertEqual(packet["results"][0]["changes"][0]["rate_pct"], 25)
            return json.dumps(
                dict(
                    conclusion=dict(text="실적 증가와 이후의 수요 개선 보도", refs=[1, 2, 3]),
                    observations=[dict(text="공시 기간에 매출이 증가했다.", refs=[1, 2])],
                    outlook=dict(text="수요가 유지된다면 추가 성장 여지가 있다.", refs=[3]),
                )
            )

        a, out = run(
            steps,
            reader,
            synthesis=lambda *args: render(request, *args, generate, table),
            search_options=request.search_options(steps),
        )
        verify_answer(q, steps, a, out)
        self.assertTrue(a["validation"]["satisfied"], a["note"])
        self.assertEqual(a["blocks"][0]["title"], "종합 판단")
        self.assertEqual(a["executionPlan"]["nodes"][-1]["evidenceCount"], 3)
        self.assertTrue(any(b["title"] == "조건부 전망" for b in a["blocks"]))

    def test_reject_unsupported_claims(self):
        req = Request("근거를 종합해줘", (), False)
        evidence = {1: (1, dict(year=2022), None), 2: (2, dict(year=2023), None)}
        item = dict(text="매출 증가", refs=[1])
        for bad in (
            dict(text="2028년 상승", refs=[2]),
            dict(text="결과", refs=[99]),
            dict(text="결과", refs=[True]),
            dict(text="결과", refs=[1]),
        ):
            with self.assertRaises(ValueError):
                validate_answer(
                    json.dumps(dict(conclusion=item, observations=[bad])), req, evidence, {1, 2}
                )

    def test_same_statement_and_units(self):
        audit = object.__new__(MoneyChecks)
        audit.samples = {}
        audit.groups = {("2023", "1000")}
        rec = dict(
            id="A",
            base_year="2023",
            unit="1000",
            sales_base="100000",
            sales_prev="90000",
            sales_pprev="50000",
            rnd_expenses_base=None,
        )
        r = dict(audit.periods(rec, {"sales"}))
        self.assertEqual([r[y]["sales"] for y in sorted(r)], [50, 90, 100])
        self.assertNotIn("reference", r[2021])
        self.assertEqual(list(audit.periods(dict(rec, unit=""), {"sales"})), [])
        self.assertFalse(
            changes(
                [
                    dict(code="1", company="가", year=2020, statement_year=2022, sales=3),
                    dict(code="1", company="가", year=2022, statement_year=2022, sales=6),
                ],
                ["sales"],
            )
        )
        with self.assertRaises(ValueError):
            check("business_documents", dict(kind="papers", focus=["매출"]))
        with self.assertRaises(ValueError):
            check("business", dict(names=["가"], metrics=["sales"], series="other"))
