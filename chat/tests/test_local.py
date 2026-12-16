from pathlib import Path
import sqlite3
import sys
import unittest
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"sources"),str(ROOT/"remote")]
from local_data import Store, bounded, check


class Safety(unittest.TestCase):
    def test_missing_file_fails_closed(self):
        with TemporaryDirectory() as directory:
            missing=Path(directory)/"not-installed.sqlite"
            with self.assertRaises(sqlite3.OperationalError):
                Store(missing)
            self.assertFalse(missing.exists())

    def test_invalid_inputs(self):
        for pair in [("sql",{}),("news",{"term":"a","sql":"x"}),("ipc",{"codes":["1"]}),
                     ("news",{"limit":True}),("companies",{"years":[2023,2025]})]:
            with self.assertRaises(ValueError):
                check(*pair)
        with self.assertRaises(ValueError):
            bounded([2010,2011],[2020,2025])
        self.assertTrue(bounded([2019,2023],[2020,2025])[1])
