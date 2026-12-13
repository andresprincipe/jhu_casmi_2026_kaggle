import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import pandas as pd

import casmi_train_2026 as training


class LocalTrainingInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def test_existing_competition_data_is_split_locally(self):
        data = pd.DataFrame({
            "ingest_lib": ["other", "other", "enveda-180"],
            "inchikey14": ["a", "b", "c"],
            "normalized_smiles": ["CCO", "CC", "C"],
            "precursor_mz": [47.0, 31.0, 17.0],
        })
        data.to_parquet(self.work / "train.parquet", index=False)
        with mock.patch.object(training, "train_test_split", return_value=(["a"], ["b"])):
            train, val = training.load_splits(str(self.work))
        self.assertEqual(train["inchikey14"].tolist(), ["a"])
        self.assertEqual(val["inchikey14"].tolist(), ["b"])

    def test_missing_local_competition_data_reports_pull_step(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run kaggle_pull.py"):
            training.load_splits(str(self.work))

    def test_explicit_splits_are_loaded_without_competition_data(self):
        data = pd.DataFrame({
            "normalized_smiles": ["CCO", "CC"],
            "ingest_lib": ["other", "enveda-180"],
        })
        train_path = self.work / "train_split.parquet"
        val_path = self.work / "val_split.parquet"
        data.to_parquet(train_path, index=False)
        data.iloc[:1].to_parquet(val_path, index=False)
        train, val = training.load_splits(str(self.work), str(train_path), str(val_path))
        self.assertEqual(train["canonical_smiles"].tolist(), ["CCO"])
        self.assertEqual(val["canonical_smiles"].tolist(), ["CCO"])

    def test_only_one_split_path_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "both --train-parquet and --val-parquet"):
            training.load_splits(str(self.work), train_parquet_path="train.parquet")

    def test_explicit_coconut_path_must_exist(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run kaggle_pull.py"):
            training.resolve_coconut_dir(str(self.work / "missing"), str(self.work))

    def test_locally_prepared_coconut_is_used(self):
        coconut = self.work / "coconut-casmi26-candidates"
        coconut.mkdir()
        self.assertEqual(training.resolve_coconut_dir(None, str(self.work)), str(coconut))

    def test_removed_download_flag_is_rejected(self):
        with mock.patch.object(sys, "argv", [
            "casmi_train_2026.py", "--train-latents-path", "train.npy",
            "--val-latents-path", "val.npy", "--download-coconut",
        ]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                training.parse_args()

    def test_notebook_passes_local_coconut_without_download_flag(self):
        latents_dir = self.work / "msbart_latents"
        latents_dir.mkdir()
        for name in ("train_split.parquet", "val_split.parquet", "train_latents.npy", "val_latents.npy"):
            (latents_dir / name).touch()
        coconut_dir = self.work / "coconut-casmi26-candidates"
        coconut_dir.mkdir()
        notebook = json.loads(Path(training.__file__).with_name("casmi_retrieval_train.ipynb").read_text())
        cell = next(cell for cell in notebook["cells"] if cell.get("id") == "81ab7011")
        namespace = {
            "Path": Path, "REPO_ROOT": self.work, "WORK_DIR": self.work,
            "os": os, "sys": sys, "time": time, "subprocess": subprocess,
        }
        with mock.patch.object(subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            exec(compile("".join(cell["source"]), "notebook training cell", "exec"), namespace)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("--coconut-dir") + 1], str(coconut_dir))
            self.assertNotIn("--download-coconut", command)


if __name__ == "__main__":
    unittest.main()
