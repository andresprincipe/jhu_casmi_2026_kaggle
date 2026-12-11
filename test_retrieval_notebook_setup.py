import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile


NOTEBOOK = Path(__file__).with_name("casmi_retrieval_train.ipynb")
MOUNTED = Path("/kaggle/input/casmi26-retrieval-checkpoint")


def cell_source(cell_id):
  notebook = json.loads(NOTEBOOK.read_text())
  return "".join(next(c for c in notebook["cells"] if c.get("id") == cell_id)["source"])


class RetrievalNotebookSetupTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name).resolve()
    self.work = self.root / "work"
    self.work.mkdir()
    self.dataset = self.root / "dataset"
    self.dataset.mkdir()
    (self.dataset / "mist_msg.pt").write_bytes(b"checkpoint")
    self.namespace = {"REPO_ROOT": self.root, "WORK_DIR": self.work}
    self.checkpoint = self.work / "retrieval_checkpoint_upload/mist_msg.pt"

  def run_setup(self, env, download, run_command=None):
    kagglehub = types.SimpleNamespace(dataset_download=download)
    with mock.patch.dict(os.environ, env, clear=True), \
         mock.patch.dict(sys.modules, {"kagglehub": kagglehub}), \
         mock.patch.object(Path, "home", return_value=self.root), \
         mock.patch.object(subprocess, "run", side_effect=run_command) as command, \
         contextlib.redirect_stdout(io.StringIO()):
      exec(compile(cell_source("e00cb58e"), "setup cell", "exec"), self.namespace)
    return command

  def test_downloads_competition_and_selected_checkpoint(self):
    def download_competition(command, check):
      self.assertEqual(command[:3], ["kaggle", "competitions", "download"])
      self.assertTrue(check)
      with zipfile.ZipFile(self.work / "competition.zip", "w") as archive:
        archive.writestr("train.parquet", b"train")
        archive.writestr("test.parquet", b"test")

    download = mock.Mock(return_value=str(self.dataset / "mist_msg.pt"))
    command = self.run_setup(
        {"KAGGLE_CHECKPOINT_DATASET": "owner/casmi26-retrieval-checkpoint"},
        download,
        download_competition,
    )
    command.assert_called_once()
    download.assert_called_once_with("owner/casmi26-retrieval-checkpoint", path="mist_msg.pt")
    self.assertTrue((self.work / "train.parquet").is_file())
    self.assertTrue((self.work / "test.parquet").is_file())
    self.assertFalse((self.work / "competition.zip").exists())
    self.assertEqual(self.checkpoint.read_bytes(), b"checkpoint")

  def test_attached_dataset_needs_no_download_or_credentials(self):
    for name in ("train.parquet", "test.parquet"):
      (self.work / name).touch()
    original_is_dir = Path.is_dir
    original_is_file = Path.is_file
    def is_dir(path):
      return path == MOUNTED or original_is_dir(path)
    def is_file(path):
      return path == MOUNTED / "mist_msg.pt" or original_is_file(path)
    download = mock.Mock()
    def copy_mounted(source, destination):
      self.assertEqual(source, MOUNTED / "mist_msg.pt")
      Path(destination).write_bytes(b"checkpoint")
    with mock.patch.object(Path, "is_dir", is_dir), \
         mock.patch.object(Path, "is_file", is_file), \
         mock.patch.object(shutil, "copy2", side_effect=copy_mounted):
      command = self.run_setup({}, download)
    command.assert_not_called()
    download.assert_not_called()
    self.assertEqual(self.checkpoint.read_bytes(), b"checkpoint")

  def test_missing_checkpoint_is_an_error(self):
    for name in ("train.parquet", "test.parquet"):
      (self.work / name).touch()
    (self.dataset / "mist_msg.pt").unlink()
    with self.assertRaisesRegex(FileNotFoundError, "mist_msg.pt"):
      self.run_setup(
          {"KAGGLE_USERNAME": "owner"},
          mock.Mock(return_value=str(self.dataset / "mist_msg.pt"))
      )

  def test_missing_file_in_attached_dataset_does_not_download(self):
    for name in ("train.parquet", "test.parquet"):
      (self.work / name).touch()
    original_is_dir = Path.is_dir
    download = mock.Mock()
    with mock.patch.object(Path, "is_dir", lambda path: path == MOUNTED or original_is_dir(path)):
      with self.assertRaisesRegex(FileNotFoundError, "mist_msg.pt"):
        self.run_setup({}, download)
    download.assert_not_called()

  def test_checkpoint_owner_from_kaggle_credentials(self):
    for name in ("train.parquet", "test.parquet"):
      (self.work / name).touch()
    self.checkpoint.parent.mkdir()
    credentials = self.root / ".kaggle"
    credentials.mkdir()
    (credentials / "kaggle.json").write_text(json.dumps({"username": "owner"}))
    download = mock.Mock(return_value=str(self.dataset / "mist_msg.pt"))
    self.run_setup({}, download)
    download.assert_called_once_with("owner/casmi26-retrieval-checkpoint", path="mist_msg.pt")

  def test_existing_checkpoint_is_reused_without_credentials_or_download(self):
    for name in ("train.parquet", "test.parquet"):
      (self.work / name).touch()
    self.checkpoint.parent.mkdir(parents=True)
    self.checkpoint.write_bytes(b"existing")
    download = mock.Mock()
    self.run_setup({}, download)
    download.assert_not_called()
    self.assertEqual(self.checkpoint.read_bytes(), b"existing")

  def test_latent_generation_uses_the_downloaded_checkpoint(self):
    self.checkpoint.parent.mkdir(parents=True)
    self.checkpoint.write_bytes(b"checkpoint")
    sample = self.work / "msbart_latents/diag_train_64.parquet"
    sample.parent.mkdir()
    sample.write_bytes(b"existing sample")
    self.namespace.update({
        "MS_BART_DIR": self.root / "MS-BART",
    })
    result = subprocess.CompletedProcess([], 0, stdout="", stderr="")
    with mock.patch.object(subprocess, "run", return_value=result) as command, \
         contextlib.redirect_stdout(io.StringIO()):
      exec(compile(cell_source("214b3293"), "latent cell", "exec"), self.namespace)
    args = command.call_args.args[0]
    self.assertEqual(args[args.index("--ckpt-path") + 1], str(self.checkpoint))
    self.assertEqual(args[args.index("--input-parquet") + 1], str(sample))
    self.assertEqual(sample.read_bytes(), b"existing sample")
    self.assertEqual(
        self.namespace["out_npy_path"],
        self.work / "msbart_latents/diag_train_64_debug_latents.npy",
    )

  def test_diagnostic_reuses_existing_sample(self):
    import pyarrow as pa
    import pyarrow.parquet as pq

    sample = self.work / "msbart_latents/diag_train_64.parquet"
    sample.parent.mkdir()
    pq.write_table(pa.table({"ms2_mzs": [[1.0, 2.0]]}), sample)
    with contextlib.redirect_stdout(io.StringIO()) as output:
      exec(compile(cell_source("3df6c67a"), "diagnostic cell", "exec"), self.namespace)
    self.assertEqual(len(self.namespace["df_diag"]), 1)
    self.assertIn("ms2_mzs", output.getvalue())

  def test_diagnostic_reads_training_data_before_sample_exists(self):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"ms2_mzs": [[float(i)] for i in range(100)]}), self.work / "train.parquet")
    with contextlib.redirect_stdout(io.StringIO()) as output:
      exec(compile(cell_source("3df6c67a"), "diagnostic cell", "exec"), self.namespace)
    self.assertEqual(len(self.namespace["df_diag"]), 64)
    self.assertIn("Sample not found", output.getvalue())
    self.assertFalse(self.namespace["sample_parquet_path"].exists())

  def test_latent_generation_creates_sample_from_training_data(self):
    import pyarrow as pa
    import pyarrow.parquet as pq

    self.checkpoint.parent.mkdir(parents=True)
    self.checkpoint.write_bytes(b"checkpoint")
    pq.write_table(pa.table({"value": list(range(100))}), self.work / "train.parquet")
    self.namespace["MS_BART_DIR"] = self.root / "MS-BART"
    result = subprocess.CompletedProcess([], 0, stdout="", stderr="")
    with mock.patch.object(subprocess, "run", return_value=result), \
         contextlib.redirect_stdout(io.StringIO()):
      exec(compile(cell_source("214b3293"), "latent cell", "exec"), self.namespace)
    self.assertEqual(pq.read_table(self.namespace["sample_parquet_path"])["value"].to_pylist(), list(range(64)))

  def test_latent_generation_surfaces_extractor_failure(self):
    self.checkpoint.parent.mkdir(parents=True)
    self.checkpoint.touch()
    sample = self.work / "msbart_latents/diag_train_64.parquet"
    sample.parent.mkdir()
    sample.touch()
    self.namespace["MS_BART_DIR"] = self.root / "MS-BART"
    result = subprocess.CompletedProcess([], 1, stdout="", stderr="extractor failed")
    with mock.patch.object(subprocess, "run", return_value=result), \
         contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()) as stderr:
      with self.assertRaises(subprocess.CalledProcessError):
        exec(compile(cell_source("214b3293"), "latent cell", "exec"), self.namespace)
    self.assertIn("extractor failed", stderr.getvalue())

  def test_latent_generation_fails_when_checkpoint_missing(self):
    self.namespace["MS_BART_DIR"] = self.root / "MS-BART"
    modules = {
        "numpy": types.ModuleType("numpy"),
        "pandas": types.ModuleType("pandas"),
        "torch": types.ModuleType("torch"),
    }
    with mock.patch.dict(sys.modules, modules):
      with self.assertRaisesRegex(FileNotFoundError, "Run the data setup cell first"):
        exec(compile(cell_source("214b3293"), "latent cell", "exec"), self.namespace)


if __name__ == "__main__":
  unittest.main()
