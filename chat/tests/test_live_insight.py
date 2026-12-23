"""Follow-up interpretation must remain bound to the most recent verified answer."""

import json
import unittest

from serving.cache import REPORTS
from serving.citations import recover_groups
from serving.insight import (
    capture,
    cited_analysis,
    explain_position,
    financial_digest,
    interpret,
    report_sections,
    report_title,
    title_source,
)
from serving.memory import remember
from serving.reference import validate_reference


class InsightTests(unittest.TestCase):
    def test_differentiate_item_number_from_position_and_project_titles_only(self):
        doc = dict(
            id=1,
            title="물류 자동화",
            term="자동화",
            domain="news",
            group="기사",
            url="link",
            match="본문 · 기사에만 있는 문장",
            date="2025-03-02",
        )
        source = dict(
            documents=[doc],
            citations=dict(
                keys=["근거", "title", "excerpt"],
                rows=[["[5]", "물류 자동화", "기사에만 있는 문장"]],
                rowLinks=["link"],
            ),
        )
        projected = title_source("기사 제목만 요약", source)
        self.assertEqual(projected["basis"][0]["text"], doc["title"])
        self.assertNotIn("기사에만", json.dumps(projected, ensure_ascii=False))
        self.assertIn("본문", explain_position("5번은 왜 포함됐나요", source)[0]["value"])
        with self.assertRaises(ValueError):
            explain_position("1번 선정 이유", source)
        with self.assertRaises(ValueError):
            title_source("특허 제목만 요약", source)
        with self.assertRaises(ValueError):
            validate_reference(dict(action="explain", key="y" * 32, analysisBack=2, restore=True))

    def test_preserve_each_observed_subject_and_citation(self):
        groups = ["첫 자료", "다음 자료"]
        result = dict(
            validation=dict(required_groups=groups, cited_groups=groups),
            blocks=[
                dict(
                    kind="table",
                    keys=["subject", "period", "자료", "count"],
                    rows=[["가", "2025년", "뉴스", 115]],
                ),
                dict(kind="text", title=groups[0], value="첫 번째 [3]"),
                dict(kind="text", title=groups[1], value="원문 제목 · 확인 [7]"),
                dict(kind="table", citations=True, rows=[["[3]"], ["[7]"]]),
            ],
        )
        saved = cited_analysis(result)
        self.assertEqual(saved["last_analysis"], dict(kind="observed", total=2, used=2))
        self.assertEqual(saved["last_observed"][1:], result["blocks"][1:])
        self.assertIn("115건", saved["last_observed"][0]["value"])

    def test_report_keeps_coverage_and_evidence_from_the_checked_analysis(self):
        ref = dict(action="report", key="y" * 32, analysisBack=2, restore=True)
        self.assertEqual(validate_reference(ref), ref)
        with self.assertRaises(ValueError):
            validate_reference(dict(action="report", key=ref["key"]))
        tables = [
            dict(kind="table", subject="서해", documentSource=k, rows=[["a"]])
            for k in ("news", "papers")
        ]
        self.assertEqual(report_title(tables), "서해 뉴스·논문 보고서")
        source = [
            dict(kind="text", title="핵심 내용", value="첫 내용 [2]\n\n다음 내용 [6]"),
            dict(kind="table", citations=True, title="근거", rows=[["[2]"], ["[6]"]]),
            dict(kind="text", title="요약 범위", value="일부 자료만 확인"),
        ]
        report = report_sections(source)
        self.assertEqual(report[0]["value"], "첫 내용 [2]")
        self.assertEqual(report[1]["value"], "다음 내용 [6]")
        self.assertEqual(report[2]["rows"], source[1]["rows"])
        self.assertEqual(report[3], source[2])
        self.assertEqual(source[1]["title"], "근거")

    def test_digest_reads_evidence_not_just_the_heading_or_generic_history(self):
        for domain, id_key, field in (
            ("news", "uid", "body"),
            ("papers", "cn", "abstract"),
            ("patents", "number", "abstract"),
        ):
            rows = [
                {
                    id_key: str(i),
                    "title": f"항만 조사 {i}",
                    field: "조석 변화에 따라 운송 일정이 달라졌다. 물동량을 집계하고 하역 대기 시간을 비교했다.",
                }
                for i in range(8)
            ]
            rows.append({**rows[0], id_key: "other"})
            data = capture(
                dict(blocks=[dict(step=1, title="조회 목록")]),
                {1: dict(rows=rows, result_complete=True)},
                [dict(op=domain)],
            )
            self.assertEqual(len(data), 8)

            def model(prompt, _):
                docs = json.loads(prompt[1]["content"])["evidence"]
                self.assertIn("하역 대기 시간", docs[0]["text"])
                self.assertEqual(docs[-1]["domain"], domain)
                self.assertNotIn("전송 대상이 아님", str(prompt))
                return json.dumps(
                    {"points": [dict(text="조석 변화에 따라 운송 일정이 달라졌다.", refs=[1])]}
                )

            for source in (dict(basis=data, summary="전송 대상이 아님"), dict(rows=rows)):
                blocks, total, used = interpret("내용 요약", source, model, digest=True)
                self.assertEqual((total, used), (1, 1))
                self.assertIn("운송 일정", blocks[0]["value"])
                self.assertTrue(blocks[1]["citations"])
            with self.assertRaises(ValueError):
                interpret(
                    "요약", dict(rows=[{id_key: "empty", "title": "본문 없음"}]), model, digest=True
                )

    def test_digest_matches_financial_table_without_raw_units(self):
        row = {"year": 2022, "sales": 123, "raw_sales": 5345}
        rows = [row, {"year": 2023, "sales": 24567890, "op_profit": -11200}]
        blocks, _, _ = interpret("표 요약", dict(rows=rows), None, digest=True)
        summary = blocks[0]["value"]
        self.assertIn("매출액(환산 백만원)  123 → 24,567,890", summary)
        self.assertIn("영업이익(환산 백만원)  미확인 → -11,200", summary)
        self.assertNotIn("5345", str(blocks))
        self.assertEqual(financial_digest(rows), summary)
        self.assertFalse(financial_digest([row, dict(row, company="별개 기업")]))

    def test_single_citation_cannot_borrow_terms_from_unrelated_documents(self):
        basis = [
            dict(id=1, group="특허 목록", domain="patents", title="운송 장치", text="운송 일정 최적화"),
            dict(
                id=2,
                group="특허 목록",
                domain="patents",
                title="저온 냉동설비",
                text="냉동설비 내부 온도조절",
            ),
        ]

        def model(*_):
            return json.dumps(
                dict(points=[dict(text="운송 일정과 냉동설비 온도조절을 다룬다.", refs=[1])])
            )

        with self.assertRaises(ValueError):
            interpret("내용 요약", dict(basis=basis), model, digest=True)

    def test_foreign_news_requires_a_korean_sentence_and_reports_missing_documents(self):
        docs = [
            dict(
                id=i,
                title=name + " releases sensors",
                date="",
                domain="news",
                group="뉴스",
                text="private body",
            )
            for i, name in enumerate(["Solace", "Lagoon"], 1)
        ]

        def model(prompt, _):
            self.assertNotIn("private body", str(prompt))
            return json.dumps(
                dict(
                    points=[
                        dict(text="Solace가 센서를 출시했다.", refs=[1]),
                        dict(text=docs[1]["title"], refs=[2]),
                    ]
                )
            )

        source = title_source("기사 제목으로 요약", dict(documents=docs))
        blocks, _, _ = interpret("요약", source, model, digest=True)
        self.assertIn("[2]", blocks[0]["coverageIssue"])
        self.assertNotIn("Lagoon", blocks[0]["value"])

    def test_technical_term_retry_supplies_only_the_missing_original_id(self):
        basis = [
            dict(
                id=1,
                domain="papers",
                group="논문",
                date="",
                title="환경 측정",
                text="지표수의 오염물질을 측정했다.",
            ),
            dict(
                id=2,
                domain="papers",
                group="논문",
                date="",
                title="Newton 반복법",
                text="비선형 방정식의 근을 계산했다.",
            ),
        ]

        def model(prompt, _):
            payload = json.loads(prompt[-1]["content"])
            self.assertEqual(payload["원어"], {"2": ["Newton"]})
            if len(payload["evidence"]) > 1:
                return json.dumps(
                    dict(
                        points=[
                            dict(text="지표수의 오염물질을 측정했다.", refs=[1]),
                            dict(text="뉴텅 반복법으로 비선형 방정식을 풀었다.", refs=[2]),
                        ]
                    )
                )
            self.assertEqual(payload["evidence"][0]["id"], 2)
            return json.dumps(
                dict(points=[dict(text="Newton 반복법으로 비선형 방정식을 풀었다.", refs=[2])])
            )

        blocks, _, _ = interpret("요약", dict(basis=basis), model, digest=True)
        self.assertIn("Newton", blocks[0]["value"])
        self.assertNotIn("뉴텅", str(blocks))
        self.assertIn("지표수", blocks[0]["value"])

    def test_failed_citation_does_not_discard_other_groups(self):
        left = dict(id=1, group="기사", title="항만 조사", date="", text="항만 물동량을 조사했다.")
        right = dict(
            id=2, group="논문", title="철도 수요", date="", text="철도 수요에 따른 운행 빈도를 비교했다."
        )
        raw = json.dumps(dict(g1="항만 물동량은 517배 늘었다.", g2=right["text"]))
        blocks, _, issues = recover_groups(
            "분석", raw, {"g1": [left], "g2": [right]}, {1: (left, {}), 2: (right, {})}
        )
        self.assertTrue(issues)
        self.assertNotIn("517", str(blocks))
        self.assertIn("원문 제목 · 항만 조사", blocks[0]["value"])
        self.assertIn(right["text"], blocks[1]["value"])

    def test_only_missing_groups_are_retried_without_losing_checked_points(self):
        basis = [
            dict(id=1, group="기사", title="항만 조사", date="", text="항만 물동량을 조사했다."),
            dict(
                id=2,
                group="논문",
                title="철도 수요",
                date="",
                text="철도 수요에 따른 운행 빈도를 비교했다.",
            ),
        ]
        first = dict(text="항만 물동량을 먼저 확인해야 한다.", refs=[1])
        other = dict(text="철도 수요 변동을 따로 확인해야 한다.", refs=[2])
        for second, expected in (([other], 2), ([], 1)):
            answers = iter([[first], second])
            sent = []

            def generate(prompt, _):
                sent.append([r["id"] for r in json.loads(prompt[-1]["content"])["evidence"]])
                return json.dumps(dict(points=next(answers)))

            blocks, total, used = interpret("해석", dict(basis=basis), generate)
            self.assertEqual(sent, [[1, 2], [2]])
            self.assertIn(first["text"], blocks[0]["value"])
            self.assertEqual((total, used), (2, expected))

    def test_failed_mixed_synthesis_keeps_both_sources_outside_transcript(self):
        scope = ("test-insight", "base")
        groups = [
            dict(
                label="해안 뉴스",
                source="news",
                terms=["항만"],
                rows=[
                    dict(
                        title="항만 물동량 조사",
                        body="항만 물동량을 조사해 발표했다. 운송 실태에 대한 구체적인 기록과 조사 방법을 공개했다.",
                        uid="n",
                    )
                ],
            ),
            dict(
                label="내륙 논문",
                source="papers",
                terms=[],
                rows=[
                    dict(
                        title="철도 수요 예측",
                        abstract="철도 수요 예측 모델의 기간별 오차를 분석했다. 강수량과 기온에 따른 오차를 비교한다.",
                        cn="p",
                    )
                ],
            ),
        ]
        result = dict(
            state="partial",
            note="해석 보류",
            blocks=[
                dict(kind="text", title="논문 근거 범위", value="표본 부족"),
                dict(kind="text", title="안내", value="이전 실패 안내"),
            ],
        )
        remember(
            result,
            dict(result_complete=False, rows=[]),
            {},
            scope,
            [],
            "",
            question="원문 두 종류 비교",
            groups=groups,
        )
        self.assertNotIn("reportKey", result)
        key = result["recapKey"]
        self.assertIsNone(REPORTS.get(("other", "base"), key))
        saved = REPORTS.get(scope, key)["output"]

        def generate(prompt, _):
            self.assertNotIn("이전 실패 안내", str(prompt))
            self.assertEqual(len(json.loads(prompt[-1]["content"])["evidence"]), 2)
            return json.dumps(
                dict(
                    points=[
                        dict(
                            text="항만 물동량과 철도 수요를 같은 기간으로 맞춰 검토할 수 있다.",
                            refs=[1, 2],
                        )
                    ]
                )
            )

        blocks, total, used = interpret("추가 해석", saved, generate)
        self.assertEqual((total, used), (2, 2))
        self.assertIn("[1][2]", blocks[0]["value"])
        self.assertEqual(blocks[-1]["value"], "표본 부족")

    def test_missing_extraneous_or_invented_reference_fails_closed(self):
        item = dict(
            id=1,
            domain="papers",
            group="예시연구소 · 논문",
            title="해수면 분석",
            text="해수면 상승을 관찰했다.",
        )
        with self.assertRaises(ValueError):
            interpret(
                "시사점",
                dict(basis=[item]),
                lambda *_: json.dumps(
                    dict(points=[dict(text="예시연구소는 해수면 연구에 집중하고 있다.", refs=[1])])
                ),
            )
        for answer in (
            "검색 예시입니다.",
            "해수면 수위가 123미터 이상 상승했다.",
            "비용을 자세하게 검토할 수 있습니다.",
        ):
            with self.assertRaises(ValueError):
                interpret(
                    "해석",
                    dict(rows=[{"title": "해수면", "count": 2}]),
                    lambda *args: json.dumps(dict(points=[dict(text=answer, refs=[1])])),
                )
        with self.assertRaises(ValueError):
            interpret("해석", dict(summary="원래 답변"), None)

    def test_periodic_data_is_not_lost_when_no_text_was_generated(self):
        rows = [{"period": "2014", "count": 1}, {"period": "2015", "count": 6}]
        result = dict(blocks=[dict(kind="table", step=1, title="연간 기사 수")])
        data = capture(result, {1: dict(result_complete=True, rows=rows)}, [dict(op="news_counts")])
        self.assertEqual(len(data), 2)
        self.assertIn("2014", data[0]["text"])
        self.assertIn("2015", data[1]["text"])

    def test_replay_scope_and_types(self):
        for ref in (
            dict(key="a" * 32, action="digest"),
            dict(key="a" * 32, analysisBack=1, action="other"),
        ):
            with self.assertRaises(ValueError):
                validate_reference(ref)
        for back in (-1, 7, True, None, "1"):
            with self.assertRaises(ValueError):
                validate_reference(dict(key="a" * 32, analysisBack=back))
        with self.assertRaises(ValueError):
            validate_reference(dict(key="a" * 32, analysisBack=0, restore=True))
        with self.assertRaises(ValueError):
            validate_reference(dict(key="a" * 32, analysisBack=1, cited=["p"]))
        ref = dict(key="b" * 32, analysisBack=3, restore=True)
        self.assertEqual(validate_reference(ref), ref)
