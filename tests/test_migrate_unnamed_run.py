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
        model = self.models / "runs/unsorted/merged.gguf"
        outputs = self.outputs / "runs/unsorted"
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
        conflict = self.models / "runs/unsorted/merged.gguf"
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "Destination already exists"):
            migrate(self.root)
        self.assertEqual(conflict.read_bytes(), b"existing")
        self.assertTrue((self.outputs / "training.json").is_file())

    def test_migrate_moves_previous_defaults_and_keeps_named_data(self):
        home = self.root / "legacy"
        inputs = {
            "data/raw/data.json": "raw export",
            "data/manifest.json": "manifest",
            "data/real/manifest.json": "named manifest",
            "models/runs/unnamed/merged.gguf": "model",
            "outputs/runs/unnamed/training.json": "receipt",
            "build/unnamed/run-chat.sh": "bundle",
        }
        for path, content in inputs.items():
            source = home / path
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(content, encoding="utf-8")
        old_checkpoint = home / "outputs/runs/unnamed/checkpoints/checkpoint-2"
        old_checkpoint.mkdir(parents=True)
        (old_checkpoint / "trainer_state.json").write_text(
            json.dumps({"best_model_checkpoint": str(old_checkpoint)}), encoding="utf-8",
        )

        migrate(home)

        for path, content in inputs.items():
            if path.startswith("data/real/"):
                target = path
            elif path.startswith("data/"):
                target = path.replace("data/", "data/unsorted/", 1)
            else:
                target = path.replace("/unnamed/", "/unsorted/", 1)
            self.assertEqual((home / target).read_text(encoding="utf-8"), content)
        new_checkpoint = home / "outputs/runs/unsorted/checkpoints/checkpoint-2"
        state = json.loads((new_checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["best_model_checkpoint"], str(new_checkpoint))
        self.assertEqual(migrate(home), [])

    def test_default_names_share_unsorted_paths_and_keep_the_existing_tag(self):
        command = [
            sys.executable, "-B", "-S", "-c",
            "import config; print(config.GGUF_FILE); print(config.TRAINING_RECEIPT); "
            "print(config.RUN_BUILD_DIR); print(config.DATA_DIR); print(config.OLLAMA_FINETUNED_MODEL)",
        ]
        for run, dataset, folder in (("", "", "unsorted"), ("unsorted", "unsorted", "unsorted"),
                                     ("unnamed", "", "unsorted"), ("pilot", "real", "pilot")):
            with self.subTest(run=run):
                environment = dict(os.environ, CYBEROGRE_HOME=str(self.root), CYBEROGRE_RUN=run,
                                   CYBEROGRE_DATASET=dataset, PYTHONPATH=str(REPOSITORY / "src"))
                result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
                tag = "friends-bot-pilot" if run == "pilot" else "friends-bot"
                self.assertEqual(result.stdout.splitlines(), [
                    str(self.models / "runs" / folder / "merged.gguf"),
                    str(self.outputs / "runs" / folder / "training.json"),
                    str(self.root / "build" / folder),
                    str(self.root / "data" / (dataset or "unsorted")),
                    tag,
                ])
