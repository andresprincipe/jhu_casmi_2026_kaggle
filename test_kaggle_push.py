import argparse
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import kaggle_push


class RetrievalPushTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.repo = self.root / "repo"
    self.repo.mkdir()
    self.work = self.root / "working"
    self.work.mkdir()
    for name in kaggle_push.RETRIEVAL_CODE_MODULES:
      (self.repo / name).write_text(name)
    self.ckpt = self.work / "zenodo_19685145" / "extracted" / "mist_msg.pt"
    self.ckpt.parent.mkdir(parents=True)
    self.ckpt.write_bytes(b"mist")
    self.latents = self.work / "msbart_latents"
    (self.latents / "nested").mkdir(parents=True)
    for name in kaggle_push.RETRIEVAL_REQUIRED_LATENT_FILES:
      (self.latents / name).write_bytes(name.encode())
    (self.latents / "latent_extractor.pt").write_bytes(b"extractor")
    (self.latents / "nested" / "test_latents.npy").write_bytes(b"test")
    patcher = mock.patch.object(kaggle_push, "REPO_DIR", str(self.repo))
    patcher.start()
    self.addCleanup(patcher.stop)

  def run_push(self, **overrides):
    options = dict(
        working_dir=str(self.work), ckpt_file=None,
        code_only=False, checkpoint_only=False, latents_only=False,
        extractor_only=False,
        run_name=None, dry_run=False,
    )
    options.update(overrides)
    with mock.patch.object(kaggle_push, "parse_args", return_value=argparse.Namespace(**options)), \
         mock.patch.object(kaggle_push, "setup_kaggle_credentials", return_value="user"), \
         mock.patch.object(kaggle_push, "upload_to_kaggle") as upload:
      kaggle_push.main()
    return upload.call_args_list

  def test_full_push_uses_exact_sources_and_latest_retrieval_run(self):
    model_root = self.work / "retrieval_checkpoints"
    for name, mtime in (("older", 100), ("newer", 200)):
      path = model_root / name / "last.ckpt"
      path.parent.mkdir(parents=True)
      path.write_bytes(name.encode())
      os.utime(path, (mtime, mtime))
    calls = self.run_push()
    datasets = {call.args[0]: Path(call.args[1]) for call in calls}
    self.assertEqual(set(datasets), {
        "user/casmi26-retrieval-checkpoint",
        "user/casmi26-retrieval-extractor",
        "user/casmi26-retrieval-code",
        "user/casmi26-retrieval-latents",
        "user/casmi26-retrieval-model",
    })
    extractor_dataset = datasets["user/casmi26-retrieval-extractor"]
    self.assertEqual(
        (extractor_dataset / "latent_extractor.pt").read_bytes(),
        b"extractor",
    )
    self.assertEqual(datasets["user/casmi26-retrieval-latents"], self.latents)
    self.assertEqual(datasets["user/casmi26-retrieval-model"], model_root / "newer")
    code = datasets["user/casmi26-retrieval-code"]
    self.assertEqual({p.name for p in code.iterdir()}, set(kaggle_push.RETRIEVAL_CODE_MODULES))
    self.assertTrue(
        {
            "msbart.py",
            "retrieval.py",
            "casmi_model_utils.py",
            "casmi_train_2026.py",
        }.issubset({p.name for p in code.iterdir()})
    )
    self.assertEqual((datasets["user/casmi26-retrieval-checkpoint"] / "mist_msg.pt").read_bytes(), b"mist")
    self.assertTrue((self.latents / "nested" / "test_latents.npy").is_file())

  def test_missing_latents_fails_before_upload(self):
    (self.latents / "train_latents.npy").unlink()
    options = argparse.Namespace(
        working_dir=str(self.work), ckpt_file=None,
        code_only=False, checkpoint_only=False, latents_only=False,
        extractor_only=False,
        run_name=None, dry_run=False,
    )
    with mock.patch.object(kaggle_push, "parse_args", return_value=options), \
         mock.patch.object(kaggle_push, "setup_kaggle_credentials") as credentials, \
         mock.patch.object(kaggle_push, "upload_to_kaggle") as upload:
      with self.assertRaisesRegex(FileNotFoundError, "train_latents.npy"):
        kaggle_push.main()
      credentials.assert_not_called()
      upload.assert_not_called()

  def test_mist_is_required_unless_checkpoint_is_explicit(self):
    self.ckpt.unlink()
    other = self.ckpt.with_name("mist_canopus.pt")
    other.write_bytes(b"other")
    with self.assertRaisesRegex(FileNotFoundError, "mist_msg.pt"):
      kaggle_push.find_retrieval_checkpoint(str(self.work))
    self.assertEqual(kaggle_push.find_retrieval_checkpoint(str(self.work), str(other)), str(other))

  def test_checkpoint_already_in_upload_directory_is_preserved(self):
    self.ckpt.unlink()
    checkpoint = self.work / "retrieval_checkpoint_upload" / "mist_msg.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"downloaded checkpoint")
    options = argparse.Namespace(
        working_dir=str(self.work), ckpt_file=None,
        code_only=False, checkpoint_only=True, latents_only=False,
        extractor_only=False,
        run_name=None, dry_run=False,
    )

    def check_upload(handle, directory, notes):
      self.assertEqual(handle, "user/casmi26-retrieval-checkpoint")
      self.assertEqual({p.name for p in Path(directory).iterdir()}, {checkpoint.name})
      self.assertEqual((Path(directory) / checkpoint.name).read_bytes(), b"downloaded checkpoint")

    with mock.patch.object(kaggle_push, "REPO_DIR", str(self.root)), \
         mock.patch.object(kaggle_push, "parse_args", return_value=options), \
         mock.patch.object(kaggle_push, "setup_kaggle_credentials", return_value="user"), \
         mock.patch.object(kaggle_push, "upload_to_kaggle", side_effect=check_upload) as upload:
      kaggle_push.main()
    self.assertEqual(checkpoint.read_bytes(), b"downloaded checkpoint")
    upload.assert_called_once()

  def test_checkpoint_nested_in_upload_directory_survives_dry_run(self):
    checkpoint = self.work / "retrieval_checkpoint_upload" / "nested" / "mist_msg.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"nested checkpoint")
    with mock.patch.object(kaggle_push, "upload_to_kaggle") as upload:
      kaggle_push.push_retrieval_checkpoint(
          "user", str(checkpoint), str(self.work), "run", dry_run=True
      )
    upload.assert_not_called()
    self.assertEqual(checkpoint.read_bytes(), b"nested checkpoint")

  def test_latents_only_does_not_require_code_or_checkpoint(self):
    self.ckpt.unlink()
    calls = self.run_push(latents_only=True)
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0].args[0], "user/casmi26-retrieval-latents")

  def test_code_and_checkpoint_only_do_not_require_latents(self):
    (self.latents / "train_latents.npy").unlink()
    (self.latents / "nested" / "test_latents.npy").unlink()
    for option, slug in (
        ("code_only", "user/casmi26-retrieval-code"),
        ("checkpoint_only", "user/casmi26-retrieval-checkpoint"),
    ):
      with self.subTest(option=option):
        calls = self.run_push(**{option: True})
        self.assertEqual([call.args[0] for call in calls], [slug])

  def test_dry_run_does_not_upload_or_require_credentials(self):
    options = argparse.Namespace(
        working_dir=str(self.work), ckpt_file=None,
        code_only=False, checkpoint_only=False, latents_only=False,
        extractor_only=False,
        run_name=None, dry_run=True,
    )
    with mock.patch.object(kaggle_push, "parse_args", return_value=options), \
         mock.patch.object(kaggle_push, "setup_kaggle_credentials") as credentials, \
         mock.patch.object(kaggle_push, "upload_to_kaggle") as upload:
      kaggle_push.main()
    credentials.assert_not_called()
    upload.assert_not_called()
    self.assertTrue((self.work / "retrieval_code_upload" / "msbart.py").is_file())
    self.assertEqual(
        (self.work / "retrieval_checkpoint_upload" / "mist_msg.pt").read_bytes(),
        b"mist",
    )
    self.assertEqual(
        (self.work / "retrieval_extractor_upload" / "latent_extractor.pt").read_bytes(),
        b"extractor",
    )

  def test_extractor_only_uploads_the_full_extractor_dataset(self):
    self.ckpt.unlink()
    calls = self.run_push(extractor_only=True)
    self.assertEqual(
        [call.args[0] for call in calls],
        ["user/casmi26-retrieval-extractor"],
    )
    self.assertEqual(
        (Path(calls[0].args[1]) / "latent_extractor.pt").read_bytes(),
        b"extractor",
    )

  def test_full_push_requires_extractor_state(self):
    (self.latents / "latent_extractor.pt").unlink()
    options = argparse.Namespace(
        working_dir=str(self.work), ckpt_file=None,
        code_only=False, checkpoint_only=False, latents_only=False,
        extractor_only=False, run_name=None, dry_run=False,
    )
    with mock.patch.object(kaggle_push, "parse_args", return_value=options), \
         mock.patch.object(kaggle_push, "setup_kaggle_credentials") as credentials, \
         mock.patch.object(kaggle_push, "upload_to_kaggle") as upload:
      with self.assertRaisesRegex(FileNotFoundError, "latent_extractor.pt"):
        kaggle_push.main()
      credentials.assert_not_called()
      upload.assert_not_called()

  def test_retrieval_flag_is_no_longer_supported(self):
    with mock.patch.object(sys, "argv", ["kaggle_push.py", "--retrieval"]):
      with self.assertRaises(SystemExit):
        kaggle_push.parse_args()

  def test_extractor_only_flag_is_supported(self):
    with mock.patch.object(sys, "argv", ["kaggle_push.py", "--extractor-only"]):
      self.assertTrue(kaggle_push.parse_args().extractor_only)


if __name__ == "__main__":
  unittest.main()
