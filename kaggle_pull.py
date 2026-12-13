"""Download Kaggle sources required for CASMI retrieval training."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import sys

from kaggle_push import (
    RETRIEVAL_CHECKPOINT_SLUG,
    RETRIEVAL_LATENTS_SLUG,
    RETRIEVAL_REQUIRED_LATENT_FILES,
    setup_kaggle_credentials,
)

REPO_DIR = Path(__file__).resolve().parent
KAGGLE_INPUT_DIR = Path("/kaggle/input")

COMPETITION_HANDLE = "enveda-CASMI26-molecule-id-mass-spectra"
COCONUT_HANDLE = "prvsiyan/coconut-casmi26-candidates"
COCONUT_SLUG = "coconut-casmi26-candidates"

COMPETITION_FILES = ("train.parquet",)
COCONUT_FILES = ("coco_meta.pkl", "coco_mass.npy")
CHECKPOINT_FILES = ("mist_msg.pt",)


class KaggleSourceResolver:
  def __init__(self, owner=None):
    self.owner = owner
    self._credentials_ready = False

  def _ensure_credentials(self):
    if not self._credentials_ready:
      username = setup_kaggle_credentials()
      self.owner = self.owner or username
      self._credentials_ready = True

  def resolve(self, slug, kind, handle=None):
    mounted_dir = KAGGLE_INPUT_DIR / slug
    if mounted_dir.is_dir():
      return mounted_dir

    self._ensure_credentials()
    if kind == "competition":
      import kagglehub

      return Path(kagglehub.competition_download(handle))

    if not handle:
      if not self.owner:
        raise RuntimeError(
            f"Cannot determine the owner for Kaggle dataset {slug!r}; "
            "pass --owner or --dataset-handle."
        )
      handle = f"{self.owner}/{slug}"

    import kagglehub

    return Path(kagglehub.dataset_download(handle))


def _find_source_file(source_dir, filename):
  direct_path = source_dir / filename
  if direct_path.is_file():
    return direct_path

  matches = list(source_dir.rglob(filename))
  if not matches:
    raise FileNotFoundError(
        f"Required file {filename!r} not found in Kaggle source {source_dir}"
    )
  if len(matches) > 1:
    raise RuntimeError(
        f"Multiple files named {filename!r} found in Kaggle source {source_dir}"
    )
  return matches[0]


def _file_is_ready(path):
  return path.is_file() and path.stat().st_size > 0


def pull_files(source_dir, destination_dir, filenames, force=False):
  """Copy required source files into the working directory and validate them."""
  destination_dir.mkdir(parents=True, exist_ok=True)
  missing = [
      name
      for name in filenames
      if force or not _file_is_ready(destination_dir / name)
  ]
  if missing:
    for name in missing:
      source_path = _find_source_file(source_dir, name)
      destination_path = destination_dir / name
      shutil.copy2(source_path, destination_path)

  invalid = [
      name for name in filenames if not _file_is_ready(destination_dir / name)
  ]
  if invalid:
    raise FileNotFoundError(
        f"Missing or empty required files in {destination_dir}: "
        f"{', '.join(invalid)}"
    )
  print(f"Ready: {destination_dir}")


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--working-dir",
      default=str(REPO_DIR / "kaggle" / "working"),
      help="Directory where training inputs will be prepared.",
  )
  parser.add_argument(
      "--owner",
      default=None,
      help="Kaggle username that owns the retrieval checkpoint and latent datasets.",
  )
  parser.add_argument(
      "--latents-handle",
      default=None,
      help="Override the retrieval latent dataset handle (owner/dataset).",
  )
  parser.add_argument(
      "--checkpoint-handle",
      default=None,
      help="Override the MIST checkpoint dataset handle (owner/dataset).",
  )
  parser.add_argument(
      "--skip-mist-checkpoint",
      action="store_true",
      help="Skip the checkpoint used only when regenerating MS-BART latents.",
  )
  parser.add_argument(
      "--skip-latents",
      action="store_true",
      help="Skip the published latent dataset when generating latents locally.",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Replace already-present required input files with downloaded copies.",
  )
  args = parser.parse_args(argv)
  if args.skip_latents and args.skip_mist_checkpoint:
    parser.error("--skip-latents requires the MIST checkpoint.")
  return args


def main(argv=None):
  args = parse_args(argv)
  working_dir = Path(args.working_dir).expanduser().resolve()
  working_dir.mkdir(parents=True, exist_ok=True)
  sources = KaggleSourceResolver(owner=args.owner)

  sources_to_pull = [
      (
          COMPETITION_HANDLE,
          "competition",
          COMPETITION_HANDLE,
          working_dir,
          COMPETITION_FILES,
      ),
      (
          COCONUT_SLUG,
          "dataset",
          COCONUT_HANDLE,
          working_dir / COCONUT_SLUG,
          COCONUT_FILES,
      ),
  ]
  if not args.skip_latents:
    sources_to_pull.append(
        (
            RETRIEVAL_LATENTS_SLUG,
            "dataset",
            args.latents_handle,
            working_dir / "msbart_latents",
            tuple(RETRIEVAL_REQUIRED_LATENT_FILES),
        )
    )
  if not args.skip_mist_checkpoint:
    sources_to_pull.append(
        (
            RETRIEVAL_CHECKPOINT_SLUG,
            "dataset",
            args.checkpoint_handle,
            working_dir / "retrieval_checkpoint_upload",
            CHECKPOINT_FILES,
        )
    )

  for slug, kind, handle, destination, filenames in sources_to_pull:
    destination.mkdir(parents=True, exist_ok=True)
    if not args.force and all(
        _file_is_ready(destination / name) for name in filenames
    ):
      print(f"Already present: {destination}")
      continue
    source_dir = sources.resolve(slug, kind, handle)
    pull_files(source_dir, destination, filenames, force=args.force)

  if args.skip_latents:
    split_command = [
        sys.executable,
        str(REPO_DIR / "msbart.py"),
        "--split-and-extract",
        "--input-parquet",
        str(working_dir / "train.parquet"),
        "--output-dir",
        str(working_dir / "msbart_latents"),
        "--ckpt-path",
        str(working_dir / "retrieval_checkpoint_upload" / "mist_msg.pt"),
        "--msbart-dir",
        str(REPO_DIR.parent / "MS-BART"),
        "--device",
        "auto",
    ]
    print("Competition data and MIST checkpoint are ready.")
    print(f"Generate local splits and latents with:\n{shlex.join(split_command)}")
    return

  train_command = [
      sys.executable,
      str(REPO_DIR / "casmi_train_2026.py"),
      "--working-dir",
      str(working_dir),
      "--train-parquet",
      str(working_dir / "msbart_latents" / "train_split.parquet"),
      "--val-parquet",
      str(working_dir / "msbart_latents" / "val_split.parquet"),
      "--train-latents-path",
      str(working_dir / "msbart_latents" / "train_latents.npy"),
      "--val-latents-path",
      str(working_dir / "msbart_latents" / "val_latents.npy"),
      "--coconut-dir",
      str(working_dir / COCONUT_SLUG),
  ]
  print("Training inputs are ready.")
  print(f"Run retrieval training with:\n{shlex.join(train_command)}")


if __name__ == "__main__":
  main()
