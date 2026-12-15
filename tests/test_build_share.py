import os
import subprocess
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import config
from build_share import BASE_MODEL, build_share
from run_artifacts import EXPORT_VERSION, write_json


class ShareBuildTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        self.destination = work / "build"
        self.model = work / "merged.gguf"
        self.modelfile = work / "Modelfile"
        self.receipt = work / "export.json"
        self.license_bytes = b"Qwen RESEARCH LICENSE AGREEMENT\nTest fixture.\n"
        self.model.write_bytes(b"GGUF fake model")
        self.modelfile.write_bytes(b"FROM ./merged.gguf\r\n")
        (work / "chat.jsonl").write_text("private fixture", encoding="utf-8")
        write_json(self.receipt, {"version": EXPORT_VERSION, "status": "complete", "base_model": BASE_MODEL})
        settings = patch.multiple(
            config, GGUF_FILE=self.model, MODELFILE=self.modelfile, EXPORT_RECEIPT=self.receipt,
            OLLAMA_FINETUNED_MODEL="friends-bot-test",
        )
        settings.start()
        self.addCleanup(settings.stop)

    def test_build_keeps_only_the_model_launcher_and_licensing(self):
        with patch("build_share.urlopen", return_value=BytesIO(self.license_bytes)):
            build_share(self.destination)
        self.assertEqual(
            {file.name for file in self.destination.iterdir()},
            {"merged.gguf", "Modelfile", "run-chat.bat", "run-chat.sh", "LICENSE.txt", "NOTICE.txt"},
        )
        self.assertEqual((self.destination / "merged.gguf").read_bytes(), self.model.read_bytes())
        self.assertEqual((self.destination / "Modelfile").read_bytes(), self.modelfile.read_bytes())
        launcher = (self.destination / "run-chat.bat").read_bytes()
        self.assertIn(b'pushd "%~dp0" || exit /b 1\r\n', launcher)
        self.assertIn(b'ollama create "friends-bot-test" -f "Modelfile"\r\n'
                      b'if errorlevel 1 goto failed\r\nollama run "friends-bot-test"\r\n', launcher)
        self.assertEqual((self.destination / "LICENSE.txt").read_bytes(), self.license_bytes)

    def test_linux_launcher_imports_and_runs_from_the_bundle_directory(self):
        bundle = self.destination.with_name("bundle with spaces")
        with patch("build_share.urlopen", return_value=BytesIO(self.license_bytes)):
            build_share(bundle)
        work = bundle.parent
        calls = work / "calls"
        fake_ollama = work / "ollama"
        fake_ollama.write_text(
            '#!/bin/sh\n'
            'printf "%s\\n" "$PWD" "$@" >> "$OLLAMA_CALLS"\n'
            'if [ "$1" = create ]; then exit "$CREATE_STATUS"; fi\n',
            encoding="ascii",
        )
        fake_ollama.chmod(0o700)
        env = dict(os.environ, PATH=f"{work}{os.pathsep}{os.environ['PATH']}", OLLAMA_CALLS=str(calls))
        script = bundle / "run-chat.sh"
        self.assertTrue(script.stat().st_mode & 0o100)
        create = [str(bundle), "create", "friends-bot-test", "-f", "Modelfile"]
        for status, expected in [(0, create + [str(bundle), "run", "friends-bot-test"]), (7, create)]:
            with self.subTest(create_status=status):
                calls.write_text("", encoding="ascii")
                result = subprocess.run([str(script)], cwd=work, env=dict(env, CREATE_STATUS=str(status)))
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls.read_text(encoding="utf-8").splitlines(), expected)

    def test_existing_build_is_preserved(self):
        self.destination.mkdir()
        marker = self.destination / "existing"
        marker.write_text("keep", encoding="utf-8")
        with patch("build_share.urlopen") as request:
            with self.assertRaises(FileExistsError):
                build_share(self.destination)
        self.assertEqual(marker.read_text(), "keep")
        request.assert_not_called()
