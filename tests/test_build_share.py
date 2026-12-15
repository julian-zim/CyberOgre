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
            {"merged.gguf", "Modelfile", "run-chat.bat", "LICENSE.txt", "NOTICE.txt"},
        )
        self.assertEqual((self.destination / "merged.gguf").read_bytes(), self.model.read_bytes())
        self.assertEqual((self.destination / "Modelfile").read_bytes(), self.modelfile.read_bytes())
        launcher = (self.destination / "run-chat.bat").read_bytes()
        self.assertIn(b'pushd "%~dp0" || exit /b 1\r\n', launcher)
        self.assertIn(b'ollama create "friends-bot-test" -f "Modelfile"\r\n'
                      b'if errorlevel 1 goto failed\r\nollama run "friends-bot-test"\r\n', launcher)
        self.assertEqual((self.destination / "LICENSE.txt").read_bytes(), self.license_bytes)

    def test_existing_build_is_preserved(self):
        self.destination.mkdir()
        marker = self.destination / "existing"
        marker.write_text("keep", encoding="utf-8")
        with patch("build_share.urlopen") as request:
            with self.assertRaises(FileExistsError):
                build_share(self.destination)
        self.assertEqual(marker.read_text(), "keep")
        request.assert_not_called()
