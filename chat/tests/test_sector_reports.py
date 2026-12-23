"""Synthetic scope, coverage and memory regressions. No live service is required."""

import unittest

from serving import sector as live_sector
from serving.cache import REPORTS
from serving.engine import run, table
from serving.memory import remember, write_recap
from serving.planner import check, propose
from serving.verify import validate_plan, verify_answer

META = {"business": {"sectors": ["광학 기기 제조업", "운송 서비스업"]}}
REPORT = "광학 기업별 뉴스 논문 특허 종합 보고서"


def example():
    return [
        dict(op="business", sector="광학", metrics=["sector"]),
        *[{"op": kind, "from": 1, "limit": 1} for kind in ("news", "papers", "patents")],
        {"op": "summary", "from": [1, 2, 3, 4], "target": "company_report"},
    ]


def read(name, args):
    # The first company has several documents, the second none, the third cannot be linked.
    if name == "business":
        rows = [
            dict(code=f"{i:06d}", company=f"예시{i}", size_code="2", sector="광학 기기 제조업")
            for i in range(1, 62)
        ]
        return dict(rows=rows, source=name, asof="2024")
    assert name == "business_documents" and args["overview"] and args["limit"] == 1
    assert len(args["codes"]) <= 60
    totals = []
    rows = []
    for code in args["codes"]:
        hits = None if code == "000003" else 0 if code == "000002" else 8
        totals.append(dict(code=code, matched=hits, years=[2020, 2024]))
        if hits:
            rows.append(
                dict(code=code, company=f"예시{int(code)}", title=args["kind"] + " 광학 소자", year=2024)
            )
    return dict(source=name, asof="2024", document_totals=totals, rows=rows)


class SectorReports(unittest.TestCase):
    def test_valid_proposals_preserve_the_actual_model_choices(self):
        prompt = "2022년 운송 업체별 매출 보고서"
        proposal = [
            dict(op="business", sector="운송", metrics=["sector", "sales"], years=[2022, 2022]),
            {"op": "summary", "target": "company_report", "from": [1]},
        ]
        self.assertEqual(check(prompt, {"steps": proposal}, META), proposal)
        for sector in ["가공", "운송기계", "서울광학"]:
            wrong = [dict(proposal[0], sector=sector), proposal[1]]
            with self.assertRaises(ValueError):
                check(prompt, {"steps": wrong}, META)

    def test_invalid_proposals_trigger_model_retry_not_local_repair(self):
        import json

        valid = example()
        valid[1], valid[3] = valid[3], valid[1]
        drafts = [
            {"steps": valid[:2] + [{"op": "summary", "target": "company_report", "from": [1, 2]}]},
            {"steps": valid},
        ]
        calls = []

        def generate(prompt, budget):
            calls.append(prompt[-1]["content"])
            return json.dumps(drafts[len(calls) - 1])

        t = {"router_calls": 0}
        steps, _, raw = propose(REPORT, META, None, "", generate, t)
        self.assertEqual(t["router_calls"], 2)
        self.assertIn("종류", t["plan_retry"])
        self.assertIn(t["plan_retry"], calls[1])
        self.assertEqual(steps, raw)
        self.assertEqual(steps, valid)
        with self.assertRaisesRegex(ValueError, "35B 계획 검증 실패"):
            propose(REPORT, META, None, "", lambda *_: '{"steps":[]}', {"router_calls": 0})

    def test_recap_is_an_explicit_model_plan(self):
        prior = dict(rows=[], summary="2곳 조회")
        proposal = [{"op": "previous"}, {"op": "summary", "from": 1, "target": "recap"}]
        t = {"router_calls": 0}
        steps, _, raw = propose(
            "이전 내용 요약",
            META,
            prior,
            "",
            lambda *_: '{"steps":[{"op":"previous"},{"op":"summary","from":1,"target":"recap"}]}',
            t,
        )
        self.assertEqual((t["router_calls"], steps, raw), (1, proposal, proposal))
        with self.assertRaises(ValueError):
            check("이전 내용 요약", {"steps": proposal}, META)
        with self.assertRaises(ValueError):
            write_recap("요약", dict(prior, note=""), "key", lambda *_: "5곳 확인")

    def test_linkage_counts_are_not_documents_or_totals(self):
        prior = dict(summary="등록 75곳 · 연결 미확인 10곳", state="partial", note="0건과 구분")
        replies = iter(["특허 문서 10건 미확인", "등록 기업 75곳 중 10곳은 연결 미확인입니다."])
        seen = []

        def generate(prompt, _):
            seen.append(prompt[0]["content"])
            return next(replies)

        result = write_recap("요약", prior, "key", generate)
        self.assertIn("10건", seen[1])
        self.assertNotIn("10건", result["blocks"][0]["value"])
        self.assertEqual(result["state"], "partial")
        self.assertEqual(result["note"], prior["note"])
        with self.assertRaises(ValueError):
            write_recap("요약", prior, "key", lambda *_: "합계 122건입니다.")

    def test_bad_sector_plan_is_rejected_without_mutating_its_steps(self):
        raw = [
            dict(op="business", sector="광학", names=["광학"], metrics=["sales"]),
            {"op": "rank", "from": 1, "key": "sales", "k": 10, "order": "desc"},
        ]
        with self.assertRaisesRegex(ValueError, "sector"):
            check("광학 기업별 매출 보고서", {"steps": raw}, META)
        self.assertEqual(raw[0]["names"], ["광학"])
        self.assertEqual(raw[1]["k"], 10)

    def test_missing_requested_source_rejected_before_execution(self):
        plan = check(REPORT, {"steps": example()}, META)
        self.assertEqual([s["op"] for s in plan], ["business", "news", "papers", "patents", "summary"])
        self.assertEqual([s["from"] for s in plan[1:4]], [1, 1, 1])
        validate_plan(REPORT, plan, None)
        with self.assertRaisesRegex(ValueError, "논문"):
            validate_plan(REPORT, plan[:2] + plan[3:4], None)

    def test_all_batches_counts_recap_and_original_table_are_distinct(self):
        frames = {}
        steps = check(REPORT, {"steps": example()}, META)
        a, out = run(
            steps, read, frames=frames, verify_scope=True, search_options={"sector_report": True}
        )
        verify_answer(REPORT, steps, a, out)
        self.assertEqual(len(a["trace"]), 7)
        self.assertEqual(len(out["rows"]), 61)
        self.assertEqual(a["state"], "partial")
        rows = {r["code"]: r for r in out["rows"]}
        for key in live_sector.TOTAL.values():
            self.assertEqual([rows[f"{i:06d}"][key] for i in (1, 2, 3, 61)], [8, 0, None, 8])
        scope = ("test", "base")
        remember(a, out, frames, scope, steps, "")
        self.assertNotEqual(a["reportKey"], a["recapKey"])
        self.assertIsNone(REPORTS.get(("test", "other"), a["recapKey"]))
        digest = REPORTS.get(scope, a["recapKey"])
        self.assertEqual(digest["tool"], "recap")
        replay = write_recap(
            "직전 내용 요약", digest["output"], a["recapKey"], lambda *_: "59곳에서 확인했습니다."
        )
        self.assertEqual(replay["reportKey"], a["reportKey"])
        self.assertEqual(replay["state"], "partial")
        self.assertEqual(replay["note"], a["note"])
        self.assertIn("59곳", replay["blocks"][0]["value"])
        self.assertEqual(len(REPORTS.get(scope, replay["reportKey"])["output"]["rows"]), 61)

    def test_incomplete_source_does_not_cancel_independent_lookup(self):
        def missing(name, args):
            value = read(name, args)
            if args.get("kind") == "papers":
                value["document_totals"].pop()
            return value

        steps = check(REPORT, {"steps": example()}, META)
        a, out = run(steps, missing, verify_scope=True, search_options={"sector_report": True})
        self.assertIn("논문", a["note"])
        self.assertFalse(out["result_complete"])
        self.assertTrue(any(t["args"].get("kind") == "patents" for t in a["trace"]))
        self.assertTrue(all(r["paper_total"] is None for r in out["rows"]))
        self.assertEqual(out["rows"][0]["patent_doc_total"], 8)

    def test_failed_narrative_preserves_verified_title_extracts(self):
        def summary(*args, facts):
            self.assertIn("61곳", facts)
            return [dict(kind="text", title="확인한 제목", value="광학 소자")], dict(
                calls=3, written=False, warning="보고서 문장 보류"
            )

        a, _ = run(example(), read, search_options={"sector_report": True}, synthesis=summary)
        self.assertEqual(a["state"], "partial")
        self.assertIn("보고서 문장 보류", a["note"])
        self.assertTrue(any(b.get("value") == "광학 소자" for b in a["blocks"]))
        self.assertFalse(a["blocks"][0].get("fold"))

    def test_topics_have_to_come_from_same_firm_and_source(self):
        steps = check(REPORT, {"steps": example()}, META)
        rows = {1: [dict(company="예시", code="100001")]}
        for i, topic in enumerate(("광학 소자 관련 기사", "광학 소자 개발", "유리 제조"), 2):
            rows[i] = [dict(code="100001", title=topic)]

        def generate(*_):
            return '{"1":"광학 소자","2":"부정확한 발췌","3":"유리 제조"}'

        blocks, meta = live_sector.interpret(REPORT, steps, rows, generate, table)
        self.assertEqual(meta["originalTitles"], 1)
        self.assertEqual(len(blocks[1]["rows"]), 3)
        self.assertNotIn("부정확", blocks[0]["value"])
        self.assertIn("광학 소자 개발", blocks[0]["value"])
        rows[3][0]["code"] = "200002"
        with self.assertRaisesRegex(ValueError, "종목코드"):
            live_sector.interpret(REPORT, steps, rows, generate, table)
