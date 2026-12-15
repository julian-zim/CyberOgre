import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataset_artifacts import artifact_lock
from migrate_unnamed_run import migrate

REPOSITORY = Path(__file__).resolve().parents[1]


class UnnamedRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=REPOSITORY)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.models = self.root / "models"
        self.outputs = self.root / "outputs"
        self.checkpoint = self.outputs / "checkpoints/checkpoint-2"
        self.checkpoint.mkdir(parents=True)
        (self.models / "base").mkdir(parents=True)
        (self.models / "merged.gguf").write_bytes(b"GGUF fixture")
        (self.outputs / "training.json").write_text("{}", encoding="utf-8")
        (self.outputs / "evaluation-test-pilot.json").write_text("{}", encoding="utf-8")
        (self.outputs / "runs/pilot").mkdir(parents=True)
        (self.outputs / "runs/pilot/training.json").write_text("named", encoding="utf-8")
        (self.checkpoint / "trainer_state.json").write_text(
            json.dumps({"best_model_checkpoint": str(self.checkpoint), "global_step": 2}), encoding="utf-8",
        )

    def test_move_preserves_model_file_and_rebases_checkpoint(self):
        original_inode = (self.models / "merged.gguf").stat().st_ino
        moved = migrate(self.root)
        model = self.models / "runs/unnamed/merged.gguf"
        outputs = self.outputs / "runs/unnamed"
        checkpoint = outputs / "checkpoints/checkpoint-2"
        self.assertIn(model, moved)
        self.assertEqual(model.stat().st_ino, original_inode)
        self.assertFalse((self.models / "merged.gguf").exists())
        self.assertTrue((self.models / "base").is_dir())
        self.assertTrue((outputs / "evaluation-test-pilot.json").is_file())
        self.assertEqual((self.outputs / "runs/pilot/training.json").read_text(), "named")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        self.assertEqual(state["best_model_checkpoint"], str(checkpoint))
        self.assertEqual(state["global_step"], 2)
        self.assertEqual(migrate(self.root), [])

    def test_destination_conflict_or_running_process_blocks_moves(self):
        with artifact_lock(self.outputs / ".lock"):
            with self.assertRaisesRegex(ValueError, "Another CyberOgre process"):
                migrate(self.root)
        conflict = self.models / "runs/unnamed/merged.gguf"
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "Destination already exists"):
            migrate(self.root)
        self.assertEqual(conflict.read_bytes(), b"existing")
        self.assertTrue((self.outputs / "training.json").is_file())

    def test_default_and_explicit_unnamed_use_the_same_paths_and_tag(self):
        command = [
            sys.executable, "-B", "-S", "-c",
            "import config; print(config.GGUF_FILE); print(config.TRAINING_RECEIPT); print(config.OLLAMA_FINETUNED_MODEL)",
        ]
        for run in ("", "unnamed", "pilot"):
            with self.subTest(run=run):
                environment = dict(os.environ, CYBEROGRE_HOME=str(self.root), CYBEROGRE_RUN=run,
                                   PYTHONPATH=str(REPOSITORY / "src"))
                result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
                folder = run or "unnamed"
                tag = "friends-bot-pilot" if run == "pilot" else "friends-bot"
                self.assertEqual(result.stdout.splitlines(), [
                    str(self.models / "runs" / folder / "merged.gguf"),
                    str(self.outputs / "runs" / folder / "training.json"),
                    tag,
                ])
