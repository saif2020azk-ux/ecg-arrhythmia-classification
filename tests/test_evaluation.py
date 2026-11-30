"""Frozen checkpoint evaluation and experiment-preservation checks."""
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ecg_pipeline import (CLASS_CODES, PREPROCESSING, ROOT, create_model,
                          file_hash, load_checkpoint, predict_cnn)


spec = importlib.util.spec_from_file_location("frozen_evaluation", ROOT / "06_evaluate_deep.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "training"
        self.run.mkdir()
        self.data = self.root / "data.npz"
        random = np.random.default_rng(9)
        self.xt = random.random((10, 187), dtype=np.float32)
        np.savez(self.data, X_train=random.random((25, 187), dtype=np.float32),
                 y_train=np.tile(np.arange(5), 5), X_test=self.xt, y_test=np.tile(np.arange(5), 2))
        np.savez(self.run / "split.npz", train=np.arange(20), validation=np.arange(20, 25))
        self.digest = file_hash(self.data)
        self.checkpoint = {
            "state_dict": create_model("resnet1d", {"dropout": .1}).state_dict(),
            "architecture": "resnet1d", "architecture_version": 1, "model_config": {"dropout": .1},
            "class_codes": CLASS_CODES, "input_length": 187, "preprocessing": PREPROCESSING,
            "epoch": 1, "dataset_sha256": self.digest,
        }
        torch.save(self.checkpoint, self.run / "resnet1d.pt")
        self.manifest = {"status": "complete", "architecture": "resnet1d", "dataset_sha256": self.digest,
                         "best_epoch": 1, "seed": 42, "train_count": 20, "validation_count": 5,
                         "test_evaluated": False}
        self.write_manifest()

    def write_manifest(self):
        (self.run / "manifest.json").write_text(json.dumps(self.manifest))

    def test_frozen_evaluation_matches_loaded_checkpoint_and_preserves_training_run(self):
        identities = {p.name: file_hash(p) for p in self.run.iterdir()}
        output = self.root / "evaluation"
        with redirect_stdout(io.StringIO()):
            result = evaluation.evaluate(self.run, self.data, output, threads=1)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["checkpoint_sha256"], identities["resnet1d.pt"])
        self.assertEqual(result["test_count"], 10)
        model, _ = load_checkpoint(self.run / "resnet1d.pt")
        with np.load(output / "probabilities.npz", allow_pickle=False) as archive:
            np.testing.assert_allclose(archive["test"], predict_cnn(model, self.xt, "cpu"), atol=1e-7)
            self.assertEqual(len(archive["validation"]), 5)
            self.assertEqual(archive["y_test"].shape, (10,))
        for p in self.run.iterdir():
            self.assertEqual(file_hash(p), identities[p.name])
        self.assertFalse(json.loads((self.run / "manifest.json").read_text())["test_evaluated"])
        self.assertTrue((output / "resnet1d_test_metrics.json").is_file())

    def test_rejects_dataset_and_checkpoint_identity_mismatches(self):
        self.manifest["dataset_sha256"] = "wrong"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "hash"):
            evaluation.verify_run(self.run, self.data)
        self.manifest["dataset_sha256"] = self.digest
        self.manifest["best_epoch"] = 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "disagree"):
            evaluation.verify_run(self.run, self.data)

    def test_rejects_incomplete_runs_and_overlapping_saved_partitions(self):
        self.manifest["status"] = "training"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "completed"):
            evaluation.verify_run(self.run, self.data)
        self.manifest["status"] = "complete"
        self.write_manifest()
        np.savez(self.run / "split.npz", train=np.arange(20), validation=np.array([19, 21, 22, 23, 24]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluation.verify_run(self.run, self.data)

    def test_rejects_existing_or_nested_outputs_before_predictions(self):
        protected = self.root / "protected"
        protected.mkdir()
        marker = protected / "keep.txt"
        marker.write_text("retain this evaluation")
        with self.assertRaisesRegex(ValueError, "new or empty"):
            evaluation.evaluate(self.run, self.data, protected)
        with self.assertRaisesRegex(ValueError, "separate"):
            evaluation.evaluate(self.run, self.data, self.run / "nested")
        self.assertEqual(marker.read_text(), "retain this evaluation")
        self.assertFalse((self.run / "nested").exists())


if __name__ == "__main__":
    unittest.main()
