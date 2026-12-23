"""Exercise shared SQL readers, plan bindings and the isolated desktop bridge offline."""

import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.executor import dispatch
from core.trajectory import teacher
from generation.build import create, prior_result
from generation.dataset import freeze
from serving.engine import run
from serving.evidence import Evidence
from settings import CONFIG, fingerprint, read
from tools.config import TOOLS
from tools.query import Query
from tools.store import Store
from training.reward import grade

ROOT = Path(__file__).resolve().parents[1]


class SharedSources(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=ROOT)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / TOOLS["database"]
        metadata = {
            "format": 1,
            "release": "fixture",
            "ranges": {"papers": [2021, 2025], "patents": ["2021-01-01", "2025-12-31"]},
            "sources": dict.fromkeys(["corpus", "filings", "papers", "patents", "evidence"], "fixture"),
        }
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE metadata(key, value);
                CREATE TABLE companies(code, company, sector, business, market);
                CREATE TABLE aliases(term, code);
                CREATE TABLE patents(number, date, title, abstract);
                CREATE TABLE patent_owners(number, code);
                CREATE TABLE papers(cn, year, title, keyword, abstract, affiliation, citations, origin);
                CREATE TABLE related(number, cn, score);
                INSERT INTO companies VALUES ('123456','별빛소재','가공','소재','예시');
                INSERT INTO aliases VALUES ('별빛소재','123456'), ('별빛','123456');
                INSERT INTO patents VALUES ('10000000001','2024-05-01','전극','집전체'),
                                           ('10000000002','2024-05-02','전극','도체');
                INSERT INTO patent_owners VALUES ('10000000001','123456'), ('10000000002','123456');
                INSERT INTO papers VALUES ('p1',2023,'전극',NULL,'집전체','별빛소재 연구소',1,'fixture'),
                                          ('p2',2024,'전극',NULL,'집전체','별빛 연구소',2,'fixture'),
                                          ('p3',2025,'전극',NULL,'집전체','다른 회사',3,'fixture'),
                                          ('p4',2025,'전극',NULL,'도체','별빛 연구소',4,'fixture');
                INSERT INTO related VALUES ('10000000001','p1',0.8);
            """)
            db.execute("INSERT INTO metadata VALUES ('coverage',?)", (json.dumps(metadata),))
            db.commit()
        self.store = Store(self.path)
        self.addCleanup(self.store.db.close)
        self.query = Query(self.store)

    def assert_replay_matches_service(self, question, steps):
        # Freeze through an independent read-only connection to the same fixture.
        reader = Evidence(factory=lambda: Store(self.path))
        with patch("generation.dataset.Evidence", return_value=reader):
            case = freeze(question, steps)
        replies = [m["content"] for m in teacher(case) if m["role"] == "assistant"]
        score = grade(case, replies, True, read(CONFIG)["reward"])
        self.assertTrue(score["passed"], score)
        self.assertEqual(score["coverage"], 1)

        frames = {}
        response, output = run(steps, self.store, frames=frames, question=question)
        self.assertEqual(response["state"], "complete", response["note"])
        self.assertEqual(output["rows"], frames[len(steps)]["rows"])
        self.assertEqual(len(case["gold"]), len(steps))
        for i, (signature, digest) in enumerate(case["gold"], 1):
            # Freeze omits full text. Every other field and the row order must agree.
            rows = [
                {k: v for k, v in row.items() if k not in {"body", "abstract", "content"}}
                for row in frames[i]["rows"]
            ]
            self.assertEqual(fingerprint(rows), digest, f"step {i}")
            if signature in case["evidence"]:
                self.assertEqual(case["evidence"][signature], rows)
        return case, response["trace"], output["rows"]

    def test_related_papers_replay_uses_the_same_company_and_selected_patent(self):
        steps = [
            {"op": "companies", "names": ["별빛소재"]},
            {"op": "patents", "from": [1], "term": "전극", "also": ["집전체"]},
            {"op": "related", "from": [2], "limit": 1},
        ]
        case, trace, rows = self.assert_replay_matches_service(
            "별빛소재의 전극 및 집전체 특허와 연결된 논문 한 편", steps
        )
        self.assertEqual(case["nodes"][1]["from"], 1)
        self.assertEqual(case["nodes"][2]["from"], 2)
        self.assertEqual(trace[1]["args"], {"codes": ["123456"], "term": "전극", "also": ["집전체"]})
        self.assertEqual(trace[2]["args"], {"number": "10000000001", "limit": 1})
        self.assertEqual([r["cn"] for r in rows], ["p1"])

    def test_observed_prerequisites_never_become_company_filters(self):
        steps = [
            {"op": "companies"},
            {"op": "papers", "from": [1], "term": "전극", "affiliation": "별빛", "field": "text"},
            {"op": "patents", "requires": [1, 2], "term": "전극", "also": ["집전체"]},
            {"op": "related", "from": 3, "limit": 1},
        ]
        case, trace, rows = self.assert_replay_matches_service(
            "명부와 별빛의 전극 논문을 확인한 뒤 전체 전극 집전체 특허에 연결된 논문 한 편", steps
        )
        self.assertEqual(case["depth"], 4)
        self.assertEqual(case["nodes"][0]["scope"], "registry")
        self.assertEqual(case["nodes"][1]["requires"], [1])
        self.assertEqual(case["nodes"][2]["requires"], [1, 2])
        self.assertEqual(trace[2]["args"], {"term": "전극", "also": ["집전체"]})
        self.assertEqual([r["cn"] for r in rows], ["p1"])

    def test_paper_rollup_matches_replay_beyond_the_preview_limit(self):
        steps = [
            {"op": "companies", "names": ["별빛소재"]},
            {"op": "papers", "from": [1], "term": "전극", "also": ["집전체"], "limit": 1},
            {"op": "rollup", "from": [2], "by": "total", "key": "count"},
        ]
        _, trace, rows = self.assert_replay_matches_service(
            "별빛소재 전극 집전체 논문 중 최신 한 편과 전체 건수", steps
        )
        self.assertEqual(trace[1]["args"]["limit"], 1)
        self.assertNotIn("limit", trace[2]["args"])
        self.assertEqual(rows, [{"count": 2}])

    def test_reviewed_steps_normalized_before_checking_scope(self):
        spec = dict(
            split="train",
            stratum="user",
            depth=2,
            question="별빛소재의 전극 특허 목록",
            steps=[
                dict(op="companies", names=["별빛소재"]),
                {"op": "patents", "from": [1], "term": "전극"},
            ],
        )
        with patch(
            "generation.dataset.Evidence", return_value=Evidence(factory=lambda: Store(self.path))
        ):
            case = create(spec, "fixture", None, {}, read(CONFIG), set())
        self.assertEqual(case["nodes"][1]["from"], 1)

    def test_unresolved_company_cannot_become_gold(self):
        with patch(
            "generation.dataset.Evidence", return_value=Evidence(factory=lambda: Store(self.path))
        ):
            with self.assertRaisesRegex(ValueError, "Unconfirmed"):
                freeze("별빛소재와 미등록 기업", [dict(op="companies", names=["별빛소재", "미등록"])])

    def test_followup_setup_reuses_canonical_steps(self):
        setup = [
            {"op": "companies", "names": ["별빛소재"]},
            {"op": "patents", "from": [1], "term": "전극", "also": ["집전체"]},
            {"op": "related", "from": [2]},
        ]
        with patch(
            "generation.dataset.Evidence", return_value=Evidence(factory=lambda: Store(self.path))
        ):
            previous = prior_result(setup)
        self.assertEqual([row["cn"] for row in previous["rows"]], ["p1"])

    def test_company_and_topic_constraints_apply_to_the_whole_population(self):
        firms = self.query.fetch({"op": "companies", "scope": "registry"}, [])
        self.assertEqual(firms, self.query.fetch({"op": "companies", "names": ["별빛"]}, []))
        self.query.step = 2
        step = {"op": "papers", "from": 1, "term": "전극", "also": ["집전체"], "limit": 1}
        rows = self.query.fetch(step, firms)
        self.assertEqual([r["cn"] for r in rows], ["p2"])
        self.assertEqual(self.query.trace[-1]["matched"], 2)
        name, args = self.query.selections[2][0]
        source = {"name": name, "args": {k: v for k, v in args.items() if k != "limit"}}
        self.assertEqual(self.query.rollup({}, source, count_only=True), [{"count": 2}])

    def test_selected_patent_supplies_the_actual_number_for_related_papers(self):
        firms = self.query.fetch({"op": "companies", "scope": "registry"}, [])
        step = {"op": "patents", "from": 1, "term": "전극", "also": ["집전체"]}
        patents = self.query.fetch(step, firms)
        self.assertEqual(len(patents), 1)
        rows = dispatch(
            {"op": "related", "from": 2},
            {2: patents},
            lambda s, parents: self.query.fetch(s, parents[0]),
        )
        self.assertEqual([r["cn"] for r in rows], ["p1"])
        self.assertEqual(self.query.trace[-1]["args"], {"number": patents[0]["number"]})

    def test_desktop_worker_and_direct_reader_have_identical_results(self):
        args = {"affiliation": "별빛소재", "term": "전극", "also": ["집전체"], "field": "text"}
        request = {"id": 42, "name": "papers", "args": args}
        worker = ROOT / "chat" / "sources" / "local_data.py"
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(worker)],
            input="[]\n" + json.dumps(request) + "\n",
            env={**os.environ, "MCP_DATA_DIR": str(self.path.parent)},
            encoding="utf8",
            capture_output=True,
            check=True,
            timeout=15,
        )
        rejected, response = map(json.loads, result.stdout.splitlines())
        self.assertIn("error", rejected["data"])
        self.assertEqual(response, {"id": 42, "data": self.store("papers", args)})
        with self.assertRaises(sqlite3.OperationalError):
            self.store.db.execute("DELETE FROM papers")

    def test_budget_counts_only_new_reads(self):
        with patch.dict(TOOLS, max_reads=1):
            self.query.read("companies")
            self.query.read("companies")
            with self.assertRaises(ValueError):
                self.query.read("aliases", term="별빛")
            self.assertEqual(len(self.query.trace), 1)
