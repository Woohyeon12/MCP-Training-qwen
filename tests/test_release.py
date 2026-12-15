"""Portable release checks. Run with python -m unittest tests.test_release from the code checkout."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import datasets
from tools.wording import loader


class ReleaseTests(unittest.TestCase):
    def test_public_mirror(self):
        spec = datasets.layout()
        result = datasets.check_public()
        self.assertEqual(result["verified_copies"], sum(map(len, spec["sources"].values())))
        self.assertEqual(result["stages"], sorted(spec["stages"]))

    def test_duplicate_native_target_and_unbound_stage(self):
        spec = datasets.layout()
        first = next(iter(spec["sources"].values()))
        with patch.object(datasets, "layout", return_value=spec):
            first.append(first[0])
            with self.assertRaisesRegex(ValueError, "Duplicate native"):
                datasets.check_public()
            first.pop()
            spec["stages"]["bad"] = "project/absent.py"
            with self.assertRaisesRegex(ValueError, "Unmapped stage"):
                datasets.check_public()

    def test_native_paths_and_stage_bindings(self):
        layout = datasets.layout()
        targets = set()
        for name, native in layout["sources"].items():
            self.assertTrue(datasets.inside(datasets.PUBLIC, name).is_file(), name)
            for target in native:
                self.assertNotIn(target, targets)
                targets.add(target)
        for binding in layout["stages"].values():
            entry = binding["entry"] if isinstance(binding, dict) else binding
            self.assertIn(entry, targets)

    def test_restore_reuses_identical_bytes_and_refuses_conflicts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "a"
            datasets.transfer(io.BytesIO(b"first"), output)
            datasets.transfer(io.BytesIO(b"first"), output)
            with self.assertRaises(FileExistsError):
                datasets.transfer(io.BytesIO(b"second"), output)
            self.assertEqual(output.read_bytes(), b"first")
            for name in ("../a", "/a", "dir/.git/config", "dir\\escape"):
                with self.assertRaises(ValueError):
                    datasets.inside(root, name)

    def test_shared_teacher_loader_and_local_override(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            public = root / "author.py"
            private = root / "wording.json"
            private.write_text('["private"]', encoding="utf-8")
            with patch.dict("os.environ", {"MCP_PRIVATE_DATA": str(root)}):
                self.assertEqual(loader(public, private.name)(), ["private"])
            public.with_name("author.py.wording.json").write_text('["local"]', encoding="utf-8")
            self.assertEqual(loader(public, private.name)(), ["local"])

    def test_balanced_selection_supports_uneven_quotas(self):
        sys.path.insert(0, str(datasets.PUBLIC / "generation/questions"))
        try:
            from select_balanced import choose, quotas
        finally:
            sys.path.pop(0)
        choices = {(b,p): [{"id": b+p, "base_plan_id": b, "variant_index": i}]
                   for b in ("left", "right") for i,p in enumerate(("one", "two"))}
        bases = quotas(["left", "right"], 3)
        profiles = quotas(["one", "two"], 3)
        selected, counts = choose(choices, bases, profiles, {}, set())
        self.assertEqual(len(selected), 3)
        self.assertEqual(dict(counts), profiles)
        with self.assertRaises(ValueError):
            choose(choices, quotas(["left", "right"], 5), quotas(["one", "two"], 5), {}, set())
