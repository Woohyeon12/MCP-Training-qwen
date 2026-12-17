from pathlib import Path
import sqlite3
import sys
import unittest
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sources"), str(ROOT / "remote")]
from local_data import Store, bounded, check, news_page


class Safety(unittest.TestCase):
    def test_missing_file_fails_closed(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "not-installed.sqlite"
            with self.assertRaises(sqlite3.OperationalError):
                Store(missing)
            self.assertFalse(missing.exists())

    def test_invalid_inputs(self):
        for pair in [
            ("sql", {}),
            ("news", {"term": "a", "sql": "x"}),
            ("ipc", {"codes": ["1"]}),
            ("news", {"limit": True}),
            ("companies", {"years": [2023, 2025]}),
        ]:
            with self.assertRaises(ValueError):
                check(*pair)
        with self.assertRaises(ValueError):
            bounded([2010, 2011], [2020, 2025])
        self.assertTrue(bounded([2019, 2023], [2020, 2025])[1])

    def test_republished_articles_do_not_fill_the_list(self):
        first = dict(
            uid="1", date="2024-03-10", title="주간 동향", media="주간지", body="해상 풍력과 환경 영향" * 25
        )
        copy = dict(first, uid="2", media="주간지; 포털", body="보도자료 " + first["body"])
        update = dict(first, uid="3", body="다른 취재 내용" * 25)
        other = dict(first, uid="4", media="일간지")
        tomorrow = dict(first, uid="5", date="2024-03-11")
        for limit, expected in [(1, ["1"]), (2, ["1", "3"]), (10, ["1", "3", "4", "5"])]:
            page, skipped = news_page(iter([first, copy, update, other, tomorrow]), limit)
            self.assertEqual([r["uid"] for r in page], expected)
            self.assertEqual(skipped, int(limit > 1))
