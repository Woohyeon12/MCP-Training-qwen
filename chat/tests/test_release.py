"""Isolated deployment checks. No network, model or user data."""

import json
import shutil
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

CHAT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHAT))
from ops.install import parse_manifest, publish


class ReleaseTests(unittest.TestCase):
    def test_manifest_rejects_private_and_escaping_paths(self):
        for name in ("../settings.py", ".env", "runs/weights.pt", "config/private.json"):
            text = f"{sha256(b'').hexdigest()}  {name}\n"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Invalid release entry"):
                parse_manifest(text, sha256(text.encode()).hexdigest())

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_install_verify_and_tamper_detection(self):
        payload = subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                "import {bundle} from './ops/release.mjs'; console.log(JSON.stringify(bundle()))",
            ],
            cwd=CHAT,
        )
        package = json.loads(payload)
        ref = {"id": package["id"]}
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            self.assertEqual(publish(base, package, "deploy"), "staged")
            self.assertEqual(publish(base, ref, "verify"), "staged")
            link = base / "mcp-current"
            if sys.platform != "win32":
                self.assertEqual(publish(base, ref, "activate"), "active")
                self.assertEqual(link.resolve(), base / "releases" / ref["id"])
            else:
                link.mkdir()
                with self.assertRaisesRegex(ValueError, "Refusing"):
                    publish(base, ref, "activate")
            changed = base / "releases" / ref["id"] / "settings.py"
            changed.write_bytes(b"# changed")
            for action in ("verify", "activate", "deploy"):
                with self.assertRaisesRegex(ValueError, "File mismatch"):
                    publish(base, package, action)
            self.assertEqual(changed.read_bytes(), b"# changed")
