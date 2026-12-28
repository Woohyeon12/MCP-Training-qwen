"""Exercise the Windows launcher without installing packages or contacting a server."""

import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("powershell.exe"), "Windows PowerShell required")
class SetupTests(unittest.TestCase):
    def test_first_run_and_invalid_settings_stop_before_install(self):
        with TemporaryDirectory(dir=ROOT, prefix="설치 경로 ") as tmp:
            folder = Path(tmp)
            for name in (
                ".env.example",
                "chat/Start-McpTest.ps1",
                "chat/ops/setup.ps1",
                "config/tools.json",
            ):
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, folder / name)
            settings = folder / ".env"

            def rejected(marker):
                result = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-NonInteractive",
                        "-ExecutionPolicy",
                        "RemoteSigned",
                        "-File",
                        str(folder / "chat/Start-McpTest.ps1"),
                        "-Setup",
                        "-NoBrowser",
                    ],
                    cwd=folder.parent,
                    capture_output=True,
                    timeout=15,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(marker, result.stderr)
                self.assertFalse((folder / ".venv").exists())

            rejected(b".env")
            example = (folder / ".env.example").read_bytes()
            self.assertEqual(settings.read_bytes(), example)
            base = "MCP_DATA_DIR=.\nKTL_CHAT_PORT=8766\nKTL_SSH_HOST=example\nKTL_RELEASE_MODE=verify\n"
            for content, marker in [
                (base + "PATH=other", b".env.example"),
                (base + "KTL_SSH_HOST=second", b".env.example"),
                (base.replace("verify", "activate"), b"KTL_RELEASE_MODE"),
                (base.replace("8766", "65536"), b"KTL_CHAT_PORT"),
                (base, b"test.sqlite"),
            ]:
                with self.subTest(marker=marker):
                    settings.write_text(content, encoding="utf8")
                    rejected(marker)
                    self.assertEqual(settings.read_text(encoding="utf8"), content)
