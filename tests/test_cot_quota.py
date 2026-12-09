import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cot_quota
import cot_text
from shared import data_digest, read, write


class VerifiedChangeTests(unittest.TestCase):
    def test_repair_schema_and_stable_historical_judge(self):
        import editor_feedback
        fresh={"quota_review":{"scope":cot_text.PLAN_SCOPE,"feedback":"삭제안은 원래 문구 한 곳만 뺀 결과여야 합니다"}}
        self.assertEqual(cot_text.edit_schema(fresh,None),cot_text.ADD_REPAIR_SCHEMA)
        self.assertEqual(editor_feedback.audit_system(True,fresh),editor_feedback.PLAN_AUDIT)
        self.assertEqual(cot_text.edit_schema({"quota_review":{"revision":1}},None),cot_text.TEXT_SCHEMA)
        self.assertEqual(editor_feedback.audit_system(True,{"quota_review":{}}),editor_feedback.AUDIT+cot_text.AUDIT_SUFFIX)

    def test_cosmetic_and_null_are_not_edits(self):
        old = "도예 공방의 첫 시편 치수 기록"
        for addition in (None, "···", old):
            with self.subTest(addition=addition), self.assertRaises(ValueError):
                cot_text.validate_change(old, cot_text.compile_edits(old, {"addition":addition,"after_removal":None}))
        ops = cot_text.compile_edits(old, {"addition":"시편에 매긴 순번으로 측정 대상을 구별한다.","after_removal":None})
        cot_text.validate_change(old, ops)

    def test_rejection_retries_only_that_id_and_resumes(self):
        cases = [{"id":str(n), "topic":"topic", "source_sha256":str(n)} for n in range(100)]
        spec = {"cases":cases, "panel_sha256":data_digest(cases)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def database(cycle):
                db = sqlite3.connect(root/"work.sqlite")
                db.execute("CREATE TABLE IF NOT EXISTS units(kind TEXT,id TEXT,payload TEXT,PRIMARY KEY(kind,id))")
                return contextlib.closing(db)
            calls = []
            def writer(item, choice, rule, **kwargs):
                calls.append(item["id"])
                base = {"source_sha256":item["source_sha256"]}
                if item["id"]=="9" and rule["quota_review"]["revision"]==1:
                    return {**base,"status":"withheld","edits":[],"feedback":"finishing evidence"}
                if item["id"]=="9":
                    self.assertEqual(rule["quota_review"]["feedback"],"finishing evidence")
                return {**base,"status":"approved","edits":[{"op":"add"}]}
            with (patch.object(cot_quota,"revision",return_value=root),
                  patch.object(cot_quota,"units_db",side_effect=database),
                  patch.object(cot_quota,"teacher",return_value=contextlib.nullcontext()),
                  patch("local_cot.rules_for",return_value={"topic":{}}),
                  patch.object(cot_quota.editor_feedback,"automatic_edit",side_effect=writer),
                  patch.object(cot_quota,"verify_case")):
                a = cot_quota.generate(2,spec,cases)
                b = cot_quota.generate(2,spec,cases)
                self.assertEqual(set(a),set(b))
                self.assertEqual((len(a),len(calls),calls.count("9")),(100,101,2))

    def test_partial_arm_is_excluded_and_combined_must_be_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(cot_quota,"active",return_value=True), patch.object(cot_quota,"revision",return_value=root),
                  patch("reviewed_cot.HOME",root)):
                for slot, count in ((32,99),(33,99),(33,100)):
                    version = f"c02-decision-{slot}"
                    write(root/(version+"-audit.json"),{"quota_protocol":cot_quota.PROTOCOL,
                          "all_edits_approved":100,"actual_changed":count})
                    if slot==32:
                        self.assertTrue(cot_quota.exclude_partial(2,slot,version))
                        self.assertTrue(cot_quota.excluded(2,slot))
                    elif count==99:
                        with self.assertRaises(ValueError):cot_quota.exclude_partial(2,slot,version)
                    else:self.assertFalse(cot_quota.exclude_partial(2,slot,version))
