import contextlib
import io
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import lightning
import numpy as np
import pandas as pd
import torch

import casmi_eval_2026 as evaluation
from casmi_model_utils import RetrievalLightningModel


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        latent_dir = self.work / "msbart_latents"
        latent_dir.mkdir()
        train = pd.DataFrame({
            "normalized_smiles": ["C", "CCC"],
            "precursor_mz": [17.0, 45.0],
        })
        val = pd.DataFrame({
            "normalized_smiles": ["CC", "CCCC"],
            "precursor_mz": [31.0, 59.0],
        })
        train.to_parquet(latent_dir / "train_split.parquet", index=False)
        val.to_parquet(latent_dir / "val_split.parquet", index=False)
        np.save(latent_dir / "val_latents.npy", np.ones((2, 4), dtype=np.float32))
        self.ckpt_root = self.work / "retrieval_checkpoints"

    def make_checkpoint(self, run_name, filename="last.ckpt"):
        checkpoint = self.ckpt_root / run_name / filename
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        model = RetrievalLightningModel(msbart_latent_dim=4, meta_dim=2, mol_feat_dim=2048, proj_dim=4)
        torch.save({
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        }, checkpoint)
        return checkpoint

    def test_runs_both_checkpoints_on_shared_pool(self):
        self.make_checkpoint("msbart_retrieval_no_latents")
        self.make_checkpoint("msbart_retrieval_with_latents")
        output = io.StringIO()
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             contextlib.redirect_stdout(output):
            evaluation.main(["--working-dir", str(self.work)])
        self.assertIn("Shared unseen pool ready: 4 candidates", output.getvalue())
        self.assertIn("[msbart_retrieval_no_latents | last.ckpt] MRR@25=", output.getvalue())
        self.assertIn("[msbart_retrieval_with_latents | last.ckpt] MRR@25=", output.getvalue())
        self.assertIn("Comparison (with_latents - no_latents)", output.getvalue())

    def test_explicit_checkpoint_and_coconut_distractor(self):
        checkpoint = self.make_checkpoint("custom", "chosen.ckpt")
        coconut = self.work / "coconut"
        coconut.mkdir()
        with (coconut / "coco_meta.pkl").open("wb") as file:
            pickle.dump({"smiles": ["CO"]}, file)
        np.save(coconut / "coco_mass.npy", np.array([32.0]))
        output = io.StringIO()
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             contextlib.redirect_stdout(output):
            evaluation.main([
                "--working-dir", str(self.work),
                "--with-latents-checkpoint", str(checkpoint),
                "--coconut-dir", str(coconut),
            ])
        self.assertIn("5 candidates", output.getvalue())
        self.assertIn("[SKIP] No checkpoint found for msbart_retrieval_no_latents", output.getvalue())
        self.assertIn("[msbart_retrieval_with_latents | chosen.ckpt] MRR@25=", output.getvalue())
        self.assertNotIn("Comparison (with_latents - no_latents)", output.getvalue())

    def test_checkpoint_selection_matches_notebook(self):
        run = self.ckpt_root / "run"
        run.mkdir(parents=True)
        last = run / "last.ckpt"
        first = run / "first.ckpt"
        second = run / "second.ckpt"
        for path, timestamp in ((last, 300), (first, 100), (second, 200)):
            path.touch()
            os.utime(path, (timestamp, timestamp))
        self.assertEqual(evaluation.pick_checkpoint(run), second)

    def test_baseline_zeroes_latents_while_retrieval_uses_real_values(self):
        val = pd.DataFrame({"canonical_smiles": ["CC"], "precursor_mz": [31.0]})
        latents = np.ones((1, 4), dtype=np.float32)
        pool = evaluation.CandidatePool(
            canonical_smiles=["CC"],
            exact_masses=np.array([29.992724]),
            mol_features=np.zeros((1, 2048), dtype=np.float32),
        )
        model = mock.MagicMock()
        model.to.return_value.eval.return_value = model
        model.encode_molecule.return_value = torch.ones((1, 4))
        model.encode_spectrum.return_value = torch.ones((1, 4))
        model.ppm_tol = 15.0
        with mock.patch.object(evaluation.RetrievalLightningModel, "load_from_checkpoint", return_value=model), \
             mock.patch.object(evaluation, "rank_candidates_for_spectrum", return_value=["CC"]):
            for use_latents in (False, True):
                result = evaluation.evaluate_checkpoint(
                    Path("test.ckpt"), use_latents, torch.device("cpu"), val, latents, pool
                )
                self.assertEqual(result["hits_at_25"], 1)
                expected = torch.ones((1, 4)) if use_latents else torch.zeros((1, 4))
                self.assertTrue(torch.equal(model.encode_spectrum.call_args.args[0], expected))

    def test_mismatched_latents_fail_explicitly(self):
        self.make_checkpoint("msbart_retrieval_with_latents")
        np.save(self.work / "msbart_latents" / "val_latents.npy", np.ones((1, 4), dtype=np.float32))
        with contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(ValueError, "Latent count \\(1\\) != val rows \\(2\\)"):
            evaluation.main(["--working-dir", str(self.work)])

    def test_no_checkpoints_fails_explicitly(self):
        with contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(FileNotFoundError, "No retrieval checkpoints"):
            evaluation.main(["--working-dir", str(self.work)])


if __name__ == "__main__":
    unittest.main()
