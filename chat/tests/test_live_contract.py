"""Offline compatibility checks for the planner, bound observations and local evidence."""

from pathlib import Path
import sqlite3
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "remote"), str(ROOT / "sources")]

from affiliations import company_terms
from local_data import paper_matches
from live_engine import run, table
from live_runtime import dispatch, parents
from live_plan import validate, bind_summary
from live_planner import check
from live_verify import verify_answer
from live_sector import overview


class Contract(unittest.TestCase):
    def test_mixed_is_a_legacy_spelling_not_a_domain_constraint(self):
        plan = [
            {"op": "papers", "term": "작물"},
            {"op": "papers", "term": "종자"},
            {"op": "summary", "from": [1, 2], "target": "mixed"},
        ]
        compiled = bind_summary(validate({"steps": plan}))
        self.assertEqual(compiled[-1], {"op": "summary", "from": [1, 2], "target": "synthesis"})
        self.assertEqual(compiled[:-1], plan[:-1])
        self.assertEqual(plan[-1]["target"], "mixed")
        with self.assertRaises(ValueError):
            check("작물 논문과 종자 논문 비교", {"steps": plan[:2] + [{"op": "summary", "from": 1}]}, {})

    def test_history_dependencies_are_not_extra_filters(self):
        plan = validate(
            {
                "steps": [
                    {"op": "companies"},
                    {
                        "op": "papers",
                        "term": "가상기업",
                        "from": [1],
                        "field": "affiliation",
                        "also": ["소재"],
                    },
                ]
            }
        )
        self.assertEqual(plan[0]["scope"], "registry")
        self.assertEqual(parents(plan[1]), [1])
        calls = []

        def read(s, inputs):
            calls.append(s)
            return [{"cn": "A"}]

        with self.assertRaises(ValueError):
            dispatch(plan[1], {1: []}, read)
        self.assertFalse(calls)
        self.assertEqual(dispatch(plan[1], {1: [{"code": "001234"}]}, read), [{"cn": "A"}])
        self.assertEqual(calls, [dict(op="papers", term="가상기업", field="affiliation", also=["소재"])])

    def test_company_and_topic_are_distinct_constraints(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE aliases(term,code);
            CREATE TABLE companies(code,company);
            CREATE TABLE papers(cn,title,abstract,keyword,affiliation);
            INSERT INTO companies VALUES('1','AA가상전자'),('2','BB가상기업');
            INSERT INTO aliases VALUES('aa가상전자','1'),('에이에이가상전자','1'),('공통','1'),('공통','2');
            INSERT INTO papers VALUES('x','광학','소재','','에이에이가상전자 연구소'),
             ('y','광학','소재','','공통 연구소'),('z','광학','수학','','AA가상전자'),
             ('w','소재','생물','','AA가상전자 광학팀');
        """)
        variants = company_terms(db, "가상전자")
        self.assertNotIn("공통", variants)
        self.assertFalse(company_terms(db, "공통"))
        where, values, basis, labels = paper_matches(
            dict(term="광학", field="text", also=["소재"], affiliation="AA가상전자"), variants
        )
        results = db.execute(
            "SELECT cn" + basis + " FROM papers p WHERE " + " AND ".join(where), labels + values
        ).fetchall()
        self.assertEqual([r[0] for r in results], ["x"])
        self.assertIn("저자 소속", results[0][1])

    def test_annual_indicator_survives_the_join_and_final_verifier(self):
        question = "뉴스에 나타난 운임과 논문 수를 연도별로 연결"
        steps = [
            dict(op="news_values", term="운임", measure="level", by="year"),
            dict(op="paper_count", years=[2022, 2023]),
            {"op": "join", "from": 1, "right": 2, "key": "year"},
        ]

        def reader(op, args):
            rows = (
                [dict(year=y, count=5) for y in [2022, 2023]] if op == "paper_count" else [dict(sample=True)]
            )
            return dict(rows=rows, source="local", asof="test")

        values = [
            dict(
                metric="운임",
                period=str(y),
                unit="원",
                basis="실측값",
                value=100 + i,
                title="기사",
                media="간행물",
                raw="운임",
                date=str(y),
                excerpt="운임 자료",
                url="",
            )
            for i, y in enumerate([2022, 2023])
        ]
        a, out = run(steps, reader, select_values=lambda *_: (values, ""), question=question)
        verify_answer(question, steps, a, out)
        self.assertEqual(a["state"], "complete", a.get("note"))
        self.assertEqual(
            [(r["year"], r["value"], r["count"]) for r in out["rows"]], [(2022, 100, 5), (2023, 101, 5)]
        )
        with self.assertRaises(ValueError):
            dispatch(steps[0], {}, lambda *_: [dict(period="2023-Q4", value=1)])

    def test_issuer_report_keeps_each_requested_document_and_company(self):
        steps = [
            dict(op="business", names=["회사 가", "회사 나"], metrics=["sector"]),
            {"op": "news", "from": 1, "limit": 3},
            {"op": "summary", "from": [1, 2], "target": "company_report"},
        ]
        firms = [
            dict(code=str(i), company=v, sector="업종" + str(i)) for i, v in enumerate(steps[0]["names"])
        ]
        docs = [dict(code=f["code"], title=f["company"] + str(i)) for f in firms for i in range(3)]
        trace = [
            dict(
                planStep=2,
                documentTotals=[dict(code=f["code"], matched=12, years=[2020, 2024]) for f in firms],
            )
        ]
        blocks, rows, subset, missing = overview(
            validate({"steps": steps}), {1: firms, 2: docs}, trace, table
        )
        self.assertFalse(missing)
        self.assertEqual(len(subset[2]), 6)
        self.assertIn("회사 가 · 등록 업종 업종0", blocks[0]["value"])
        self.assertEqual([r["news_total"] for r in rows], [12, 12])
        self.assertTrue(all(r["news_example"].count(r["company"]) == 3 for r in rows))
