from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import kaggle_pull


class KagglePullTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.inputs = self.root / "input"
    self.inputs.mkdir()
    self.working = self.root / "working"
    self.sources = {
        kaggle_pull.COMPETITION_HANDLE: {
            "train.parquet": b"train",
        },
        kaggle_pull.COCONUT_SLUG: {
            "coco_meta.pkl": b"meta",
            "coco_mass.npy": b"masses",
        },
        kaggle_pull.RETRIEVAL_LATENTS_SLUG: {
            name: name.encode()
            for name in kaggle_pull.RETRIEVAL_REQUIRED_LATENT_FILES
        },
        kaggle_pull.RETRIEVAL_CHECKPOINT_SLUG: {
            "mist_msg.pt": b"checkpoint",
        },
    }
    for slug, files in self.sources.items():
      source_dir = self.inputs / slug
      source_dir.mkdir()
      for name, content in files.items():
        (source_dir / name).write_bytes(content)

  def run_pull(self, *args):
    with mock.patch.object(kaggle_pull, "KAGGLE_INPUT_DIR", self.inputs), \
         mock.patch.object(kaggle_pull, "setup_kaggle_credentials") as credentials:
      kaggle_pull.main(["--working-dir", str(self.working), *args])
    return credentials

  def test_copies_all_mounted_sources_and_prints_training_command(self):
    with mock.patch("builtins.print") as output:
      credentials = self.run_pull()
    credentials.assert_not_called()

    expected = {
        self.working / "train.parquet": b"train",
        self.working / kaggle_pull.COCONUT_SLUG / "coco_meta.pkl": b"meta",
        self.working / kaggle_pull.COCONUT_SLUG / "coco_mass.npy": b"masses",
        self.working / "retrieval_checkpoint_upload" / "mist_msg.pt": b"checkpoint",
    }
    for name in kaggle_pull.RETRIEVAL_REQUIRED_LATENT_FILES:
      expected[self.working / "msbart_latents" / name] = name.encode()
    for path, content in expected.items():
      self.assertEqual(path.read_bytes(), content)
    self.assertTrue(
        any("casmi_train_2026.py" in str(call) for call in output.call_args_list)
    )

  def test_downloads_unmounted_sources_with_expected_handles(self):
    download_root = self.root / "downloads"
    download_root.mkdir()
    downloads = {}
    for slug, files in self.sources.items():
      source_dir = download_root / slug
      source_dir.mkdir()
      for name, content in files.items():
        (source_dir / name).write_bytes(content)
      downloads[slug] = source_dir

    kagglehub = types.SimpleNamespace(
        competition_download=mock.Mock(
            side_effect=lambda handle: str(downloads[handle])
        ),
        dataset_download=mock.Mock(
            side_effect=lambda handle: str(downloads[handle.split("/")[-1]])
        ),
    )
    with mock.patch.object(kaggle_pull, "KAGGLE_INPUT_DIR", self.root / "empty"), \
         mock.patch.object(kaggle_pull, "setup_kaggle_credentials", return_value="owner"), \
         mock.patch.dict("sys.modules", {"kagglehub": kagglehub}):
      kaggle_pull.main(
          [
              "--working-dir",
              str(self.working),
              "--owner",
              "owner",
          ]
      )

    kagglehub.competition_download.assert_called_once_with(
        kaggle_pull.COMPETITION_HANDLE
    )
    self.assertEqual(
        {call.args[0] for call in kagglehub.dataset_download.call_args_list},
        {
            "prvsiyan/coconut-casmi26-candidates",
            f"owner/{kaggle_pull.RETRIEVAL_LATENTS_SLUG}",
            f"owner/{kaggle_pull.RETRIEVAL_CHECKPOINT_SLUG}",
        },
    )

  def test_skips_mist_checkpoint_when_requested(self):
    self.run_pull("--skip-mist-checkpoint")
    self.assertFalse(
        (self.working / "retrieval_checkpoint_upload" / "mist_msg.pt").exists()
    )

  def test_skips_published_latents_and_prints_local_generation_command(self):
    with mock.patch("builtins.print") as output:
      self.run_pull("--skip-latents")

    self.assertTrue((self.working / "train.parquet").is_file())
    self.assertTrue(
        (self.working / "retrieval_checkpoint_upload" / "mist_msg.pt").is_file()
    )
    self.assertFalse(
        (self.working / "msbart_latents" / "train_latents.npy").exists()
    )
    self.assertTrue(
        any("--split-and-extract" in str(call) for call in output.call_args_list)
    )

  def test_skipping_latents_requires_the_mist_checkpoint(self):
    with self.assertRaises(SystemExit) as exit_error:
      kaggle_pull.parse_args(["--skip-latents", "--skip-mist-checkpoint"])
    self.assertEqual(exit_error.exception.code, 2)

  def test_missing_required_source_file_fails_explicitly(self):
    (self.inputs / kaggle_pull.RETRIEVAL_LATENTS_SLUG / "val_latents.npy").unlink()
    with self.assertRaisesRegex(FileNotFoundError, "val_latents.npy"):
      self.run_pull()

  def test_existing_inputs_are_reused_without_download(self):
    self.run_pull()
    credentials = self.run_pull()
    credentials.assert_not_called()


if __name__ == "__main__":
  unittest.main()
