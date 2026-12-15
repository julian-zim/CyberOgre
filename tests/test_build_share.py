import os
import subprocess
import sys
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
            RUN_NAME="test", OLLAMA_FINETUNED_MODEL="friends-bot-test",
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
        modelfile = (self.destination / "Modelfile").read_text(encoding="ascii")
        self.assertTrue(modelfile.startswith("FROM ./merged.gguf\n"))
        self.assertIn('SYSTEM """You are simulating a group chat between friends.', modelfile)
        self.assertIn("Given the recent chat transcript", modelfile)
        self.assertIn("Answer in the format 'Name: message'.", modelfile)
        self.assertIn('{{ range .Messages }}{{ if or (eq .Role "user") (eq .Role "assistant") }}', modelfile)
        launcher = (self.destination / "run-chat.bat").read_bytes()
        self.assertIn(b'pushd "%~dp0" || exit /b 1\r\n', launcher)
        self.assertIn(b'set "OLLAMA_HOST=127.0.0.1:11434"\r\n', launcher)
        self.assertIn(b'ollama create "cyberogre-share-test" -f "Modelfile"\r\n'
                      b'if errorlevel 1 goto failed\r\n', launcher)
        self.assertIn(b'ollama run "cyberogre-share-test"\r\n', launcher)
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
            '[ "$OLLAMA_HOST" = 127.0.0.1:11434 ] || exit 8\n'
            'printf "%s\\n" "$PWD" "$@" >> "$OLLAMA_CALLS"\n'
            'if [ "$1" = create ]; then exit "$CREATE_STATUS"; fi\n',
            encoding="ascii",
        )
        fake_ollama.chmod(0o700)
        env = dict(os.environ, PATH=f"{work}{os.pathsep}{os.environ['PATH']}",
                   OLLAMA_CALLS=str(calls), OLLAMA_HOST="example.invalid")
        script = bundle / "run-chat.sh"
        self.assertTrue(script.stat().st_mode & 0o100)
        create = [str(bundle), "create", "cyberogre-share-test", "-f", "Modelfile"]
        for status, expected in [(0, create + [str(bundle), "run", "cyberogre-share-test"]), (7, create)]:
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

    def test_cli_builds_separate_bundles_for_named_and_unnamed_runs(self):
        home = self.destination.parent
        self.destination.mkdir()
        legacy_model = self.destination / "merged.gguf"
        legacy_model.write_bytes(b"GGUF legacy")
        command = [sys.executable, "-B", "-c", """
from io import BytesIO
from unittest.mock import patch

from build_share import main

with patch('build_share.urlopen', return_value=BytesIO(b'Qwen RESEARCH LICENSE AGREEMENT\\nTest fixture.')):
    main()
"""]
        for run in ("real-5k", "obfuscated-5k", ""):
            folder = run or "unsorted"
            model_dir = home / "models" / "runs" / folder
            model_dir.mkdir(parents=True)
            weights = f"GGUF {folder}".encode("ascii")
            (model_dir / "merged.gguf").write_bytes(weights)
            (model_dir / "Modelfile").write_bytes(self.modelfile.read_bytes())
            receipt = home / "outputs" / "runs" / folder / "export.json"
            write_json(receipt, {"version": EXPORT_VERSION, "status": "complete", "base_model": BASE_MODEL})
            env = dict(os.environ, CYBEROGRE_HOME=str(home), CYBEROGRE_RUN=run, PYTHONPATH=str(config.ROOT))
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            bundle = self.destination / folder
            self.assertEqual((bundle / "merged.gguf").read_bytes(), weights)
            model_name = f"cyberogre-share-{folder}"
            self.assertIn(f"exec ollama run {model_name}\n", (bundle / "run-chat.sh").read_text())
        self.assertEqual(legacy_model.read_bytes(), b"GGUF legacy")
