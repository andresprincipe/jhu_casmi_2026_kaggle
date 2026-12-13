"""Push the latest CASMI 2026 inference/retrieval code and checkpoint files to Kaggle datasets.

Standalone: only needs `kagglehub` (no torch/lightning), so it can run anywhere the
checkpoints are available.

Datasets managed:
- <user>/casmi26-denovo-checkpoint: best.ckpt, last.ckpt, tokenizer.json, model_config.json
- <user>/casmi26-denovo-code: denovo.py, casmi_model_utils.py, casmi_processing.py
- <user>/casmi26-retrieval-checkpoint: mist_msg.pt (or specified checkpoint file)
- <user>/casmi26-retrieval-code: msbart.py, retrieval.py, casmi_model_utils.py, casmi_train_2026.py
- <user>/casmi26-retrieval-latents: contents of msbart_latents/
- <user>/casmi26-retrieval-model: latest trained retrieval run, if present

Usage:
    python kaggle_push.py                                   # push denovo code + latest run checkpoint
    python kaggle_push.py --retrieval                       # push retrieval assets
    python kaggle_push.py --retrieval --code-only           # push only retrieval code modules
    python kaggle_push.py --retrieval --checkpoint-only     # push only retrieval checkpoint file
    python kaggle_push.py --retrieval --latents-only        # push only the latent files
    python kaggle_push.py --retrieval --ckpt-file path/to/mist_msg.pt
    python kaggle_push.py --dry-run                         # stage files locally, upload nothing
"""

import argparse
import contextlib
import getpass
import io
import json
import os
import re
import shutil
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

DENOVO_CHECKPOINT_SLUG = "casmi26-denovo-checkpoint"
DENOVO_CODE_SLUG = "casmi26-denovo-code"
RETRIEVAL_CHECKPOINT_SLUG = "casmi26-retrieval-checkpoint"
RETRIEVAL_CODE_SLUG = "casmi26-retrieval-code"
RETRIEVAL_LATENTS_SLUG = "casmi26-retrieval-latents"
RETRIEVAL_MODEL_SLUG = "casmi26-retrieval-model"

DENOVO_INFERENCE_MODULES = [
    "denovo.py",
    "casmi_model_utils.py",
    "casmi_processing.py",
]
RETRIEVAL_CODE_MODULES = [
    "msbart.py",
    "retrieval.py",
    "casmi_model_utils.py",
    "casmi_train_2026.py",
]
RETRIEVAL_REQUIRED_LATENT_FILES = [
    "train_split.parquet",
    "val_split.parquet",
    "train_latents.npy",
    "val_latents.npy",
]
RUN_METADATA_FILES = ["tokenizer.json", "model_config.json"]


def setup_kaggle_credentials():
  """Make sure ~/.kaggle/kaggle.json exists and return the Kaggle username."""
  kaggle_path = os.path.expanduser("~/.kaggle/kaggle.json")
  local_kaggle_path = os.path.join(REPO_DIR, "kaggle.json")

  if os.path.exists(local_kaggle_path):
    os.makedirs(os.path.dirname(kaggle_path), exist_ok=True)
    shutil.copy(local_kaggle_path, kaggle_path)
    os.chmod(kaggle_path, 0o600)
    print(f"Found local kaggle.json in {REPO_DIR} and copied it to {kaggle_path}")

  def read_valid():
    try:
      with open(kaggle_path) as f:
        data = json.load(f)
      return data if "username" in data and "key" in data else None
    except (OSError, ValueError):
      return None

  creds = read_valid()
  if creds is None:
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if not (username and key) and "google.colab" in sys.modules:
      try:
        from google.colab import userdata

        username, key = userdata.get("KAGGLE_USERNAME"), userdata.get(
            "KAGGLE_KEY"
        )
      except Exception:
        username = key = None
    if username and key:
      creds = {"username": username, "key": key}
    else:
      print(
          f"Error: No 'kaggle.json' found in the current directory ({REPO_DIR})"
          " or ~/.kaggle/."
      )
      can_prompt = "google.colab" in sys.modules or bool(
          sys.stdin and sys.stdin.isatty()
      )
      if not can_prompt:
        raise RuntimeError(
            "No Kaggle credentials found. Please place 'kaggle.json' in"
            f" {REPO_DIR}, set KAGGLE_USERNAME and KAGGLE_KEY, or run with %run."
        )
      print(
          "Paste your kaggle.json contents, e.g."
          ' {"username":"your_user","key":"your_api_key"}'
      )
      creds = json.loads(
          getpass.getpass("Paste kaggle.json content (hidden): ").strip()
      )
    os.makedirs(os.path.dirname(kaggle_path), exist_ok=True)
    with open(kaggle_path, "w") as f:
      json.dump(creds, f)
  os.chmod(kaggle_path, 0o600)
  print("Kaggle credentials ready.")
  return creds["username"]


def upload_to_kaggle(handle, directory, version_notes):
  """Upload a dataset, hiding tqdm's cursor-control codes that render as blank lines."""
  import kagglehub

  stderr_buffer = io.StringIO()
  try:
    with contextlib.redirect_stderr(stderr_buffer):
      kagglehub.dataset_upload(handle, directory, version_notes=version_notes)
  finally:
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stderr_buffer.getvalue())
    lines = [
        line.strip()
        for line in text.replace("\r", "\n").splitlines()
        if line.strip() and not re.match(r"Uploading:\s+\d+%", line.strip())
    ]
    if lines:
      print("\n".join(lines))
  print(f"Uploaded: https://www.kaggle.com/datasets/{handle}")


def resolve_dataset_dir(handle, slug):
  """Resolve a Kaggle dataset directory in offline Kaggle (/kaggle/input) or Colab/Run:ai."""
  kaggle_input_dir = os.path.join("/kaggle/input", slug)
  if os.path.isdir(kaggle_input_dir):
    return kaggle_input_dir
  import kagglehub

  return kagglehub.dataset_download(handle)


def find_latest_run_dir(working_dir, run_name=None, checkpoint_subdir="model_checkpoints"):
  """Return the checkpoint directory of run_name, or of the most recently modified run."""
  root = os.path.join(working_dir, checkpoint_subdir)
  if run_name:
    run_dir = os.path.join(root, run_name)
    if not os.path.isdir(run_dir):
      raise FileNotFoundError(
          f"No checkpoint directory for run {run_name!r}: {run_dir}"
      )
    return run_dir

  candidates = []
  if os.path.isdir(root):
    for name in os.listdir(root):
      path = os.path.join(root, name)
      ckpts = (
          [
              os.path.join(path, f)
              for f in os.listdir(path)
              if f.endswith(".ckpt")
          ]
          if os.path.isdir(path)
          else []
      )
      if ckpts:
        candidates.append((max(os.path.getmtime(c) for c in ckpts), path))
  if not candidates:
    raise FileNotFoundError(
        f"No runs with .ckpt files found under {root}. Train first, or pass"
        " --working-dir."
    )
  return max(candidates)[1]


def find_retrieval_checkpoint(working_dir, ckpt_file=None):
  """Locate mist_msg.pt (or user-specified checkpoint) without committing weights to git."""
  if ckpt_file:
    if not os.path.isfile(ckpt_file):
      raise FileNotFoundError(f"Specified --ckpt-file not found: {ckpt_file}")
    return os.path.abspath(ckpt_file)

  search_roots = [
      os.path.join(working_dir, "zenodo_19685145", "extracted"),
      os.path.join(working_dir, "zenodo_19685145"),
      REPO_DIR,
  ]
  for root in search_roots:
    if not os.path.isdir(root):
      continue
    for dirpath, _, filenames in os.walk(root):
      if "mist_msg.pt" in filenames:
        return os.path.join(dirpath, "mist_msg.pt")

  raise FileNotFoundError(
      "No mist_msg.pt checkpoint found under"
      f" {working_dir}/zenodo_19685145/extracted or {REPO_DIR}. Pass"
      " --ckpt-file explicitly to use a different checkpoint."
  )


def stage_checkpoint_dataset(run_dir, upload_dir):
  """Copy best.ckpt, last.ckpt (if present), tokenizer.json and model_config.json into upload_dir."""
  missing = [
      f
      for f in RUN_METADATA_FILES
      if not os.path.exists(os.path.join(run_dir, f))
  ]
  if missing:
    raise FileNotFoundError(
        f"{', '.join(missing)} not found in {run_dir}. These are written by"
        " casmi_train_2026.py after training; re-run training to regenerate"
        " them."
    )
  with open(os.path.join(run_dir, "model_config.json")) as f:
    config = json.load(f)

  best_name = config.get("source_checkpoint")
  best_path = os.path.join(run_dir, best_name) if best_name else None
  if not best_path or not os.path.exists(best_path):
    raise FileNotFoundError(
        f"Best checkpoint {best_name!r} listed in model_config.json not found"
        f" in {run_dir}."
    )

  shutil.rmtree(upload_dir, ignore_errors=True)
  os.makedirs(upload_dir)
  shutil.copy(best_path, os.path.join(upload_dir, "best.ckpt"))
  last_path = os.path.join(run_dir, "last.ckpt")
  if os.path.exists(last_path):
    shutil.copy(last_path, os.path.join(upload_dir, "last.ckpt"))
  for name in RUN_METADATA_FILES:
    shutil.copy(os.path.join(run_dir, name), os.path.join(upload_dir, name))

  for name in sorted(os.listdir(upload_dir)):
    print(
        f"{name}:"
        f" {os.path.getsize(os.path.join(upload_dir, name)) / 1e6:.6f} MB"
    )
  return config


def stage_retrieval_checkpoint_dataset(ckpt_path, upload_dir):
  """Stage FRIGID/MIST checkpoint (e.g., mist_msg.pt) into upload_dir."""
  shutil.rmtree(upload_dir, ignore_errors=True)
  os.makedirs(upload_dir)
  dest_name = os.path.basename(ckpt_path)
  shutil.copy(ckpt_path, os.path.join(upload_dir, dest_name))
  for name in sorted(os.listdir(upload_dir)):
    print(
        f"{name}:"
        f" {os.path.getsize(os.path.join(upload_dir, name)) / 1e6:.6f} MB"
    )


def stage_code_dataset(code_dir, modules):
  shutil.rmtree(code_dir, ignore_errors=True)
  os.makedirs(code_dir)
  missing = [
      m for m in modules if not os.path.exists(os.path.join(REPO_DIR, m))
  ]
  if missing:
    raise FileNotFoundError(
        f"Missing code modules in {REPO_DIR}: {', '.join(missing)}"
    )
  for module_name in modules:
    shutil.copy(
        os.path.join(REPO_DIR, module_name), os.path.join(code_dir, module_name)
    )


def push_denovo_checkpoint(
    kaggle_username, run_dir, working_dir, run_name, dry_run=False
):
  upload_dir = os.path.join(working_dir, "checkpoint_upload")
  config = stage_checkpoint_dataset(run_dir, upload_dir)
  if dry_run:
    print(
        f"[dry-run] Staged checkpoint dataset in {upload_dir}; not uploading."
    )
    return
  notes = f"{run_name}: {config.get('monitor')}={config.get('best_score')}"
  upload_to_kaggle(
      f"{kaggle_username}/{DENOVO_CHECKPOINT_SLUG}", upload_dir, notes
  )
  print(
      "In a Kaggle notebook the files appear under"
      f" /kaggle/input/{DENOVO_CHECKPOINT_SLUG}/"
  )


def push_retrieval_checkpoint(
    kaggle_username, ckpt_path, working_dir, run_name, dry_run=False
):
  upload_dir = os.path.join(working_dir, "retrieval_checkpoint_upload")
  stage_retrieval_checkpoint_dataset(ckpt_path, upload_dir)
  if dry_run:
    print(
        "[dry-run] Staged retrieval checkpoint dataset in"
        f" {upload_dir}; not uploading."
    )
    return
  notes = f"{run_name}: {os.path.basename(ckpt_path)}"
  upload_to_kaggle(
      f"{kaggle_username}/{RETRIEVAL_CHECKPOINT_SLUG}", upload_dir, notes
  )
  print(
      "In a Kaggle notebook the files appear under"
      f" /kaggle/input/{RETRIEVAL_CHECKPOINT_SLUG}/"
  )


def push_retrieval_directory(kaggle_username, directory, slug, run_name, dry_run):
  if dry_run:
    print(f"[dry-run] Would upload {directory} to {slug}; not uploading.")
    return
  upload_to_kaggle(f"{kaggle_username}/{slug}", directory, run_name)
  print(f"In a Kaggle notebook the files appear under /kaggle/input/{slug}/")


def push_code(
    kaggle_username,
    working_dir,
    run_name,
    modules,
    slug,
    stage_subdir,
    dry_run=False,
):
  code_dir = os.path.join(working_dir, stage_subdir)
  stage_code_dataset(code_dir, modules)
  if dry_run:
    print(
        f"[dry-run] Staged code dataset in {code_dir}: {', '.join(modules)};"
        " not uploading."
    )
    return
  upload_to_kaggle(
      f"{kaggle_username}/{slug}", code_dir, f"{run_name}: code modules"
  )
  print(f"In a Kaggle notebook the files appear under /kaggle/input/{slug}/")


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--run-name",
      default=None,
      help=(
          "Run under <working-dir>/model_checkpoints/ to push (default: most"
          " recent)."
      ),
  )
  parser.add_argument(
      "--working-dir", default=os.path.join(REPO_DIR, "kaggle", "working")
  )
  parser.add_argument(
      "--retrieval",
      action="store_true",
      help=(
          "Push MS-BART latent-generation and retrieval training code, latents,"
          " and the FRIGID/MIST checkpoint."
      ),
  )
  parser.add_argument(
      "--ckpt-file",
      default=None,
      help="Explicit path to retrieval checkpoint (e.g., mist_msg.pt).",
  )
  only = parser.add_mutually_exclusive_group()
  only.add_argument(
      "--code-only", action="store_true", help="Push only the code modules."
  )
  only.add_argument(
      "--checkpoint-only",
      action="store_true",
      help="Push only the checkpoint files.",
  )
  only.add_argument(
      "--latents-only",
      action="store_true",
      help="Push only the retrieval latent directory (requires --retrieval).",
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Stage the upload folders but do not upload.",
  )
  args, _ = parser.parse_known_args()
  if args.latents_only and not args.retrieval:
    parser.error("--latents-only requires --retrieval")
  return args


def main():
  args = parse_args()
  working_dir = os.path.abspath(args.working_dir)

  if args.retrieval:
    include_checkpoint = not (args.code_only or args.latents_only)
    include_code = not (args.checkpoint_only or args.latents_only)
    include_latents = not (args.code_only or args.checkpoint_only)
    ckpt_path = (
        find_retrieval_checkpoint(working_dir, args.ckpt_file)
        if include_checkpoint
        else None
    )
    latents_dir = os.path.join(working_dir, "msbart_latents")
    if include_latents:
      if not os.path.isdir(latents_dir):
        raise FileNotFoundError(f"Latent directory not found: {latents_dir}")
      missing_latent_files = [
          name
          for name in RETRIEVAL_REQUIRED_LATENT_FILES
          if not os.path.isfile(os.path.join(latents_dir, name))
          or os.path.getsize(os.path.join(latents_dir, name)) == 0
      ]
      if missing_latent_files:
        raise FileNotFoundError(
            f"Missing or empty required retrieval latent files in {latents_dir}:"
            f" {', '.join(missing_latent_files)}. Generate the train/validation"
            " splits and latents before pushing."
        )
    if include_code:
      missing = [
          name for name in RETRIEVAL_CODE_MODULES
          if not os.path.isfile(os.path.join(REPO_DIR, name))
      ]
      if missing:
        raise FileNotFoundError(
            f"Missing code modules in {REPO_DIR}: {', '.join(missing)}"
        )
    model_dir = None
    model_root = os.path.join(working_dir, "retrieval_checkpoints")
    if include_checkpoint and include_code and os.path.isdir(model_root):
      try:
        model_dir = find_latest_run_dir(
            working_dir, checkpoint_subdir="retrieval_checkpoints"
        )
      except FileNotFoundError:
        print(f"Warning: No trained retrieval checkpoint found under {model_root}.")
    elif include_checkpoint and include_code:
      print(f"Warning: No trained retrieval checkpoint found under {model_root}.")
    if ckpt_path:
      print(f"Using retrieval checkpoint: {ckpt_path}")
    if model_dir:
      print(f"Using trained retrieval run: {model_dir}")
    run_name = (
        args.run_name
        or (os.path.basename(ckpt_path) if ckpt_path else "retrieval_push")
    )
    kaggle_username = None if args.dry_run else setup_kaggle_credentials()
    if include_checkpoint:
      push_retrieval_checkpoint(
          kaggle_username, ckpt_path, working_dir, run_name, args.dry_run
      )
    if include_code:
      push_code(
          kaggle_username,
          working_dir,
          run_name,
          modules=RETRIEVAL_CODE_MODULES,
          slug=RETRIEVAL_CODE_SLUG,
          stage_subdir="retrieval_code_upload",
          dry_run=args.dry_run,
      )
    if include_latents:
      push_retrieval_directory(
          kaggle_username, latents_dir, RETRIEVAL_LATENTS_SLUG, run_name, args.dry_run
      )
    if model_dir:
      push_retrieval_directory(
          kaggle_username, model_dir, RETRIEVAL_MODEL_SLUG, run_name, args.dry_run
      )
    return

  run_dir = None
  if not args.code_only:
    run_dir = find_latest_run_dir(working_dir, args.run_name)
    print(f"Using run directory: {run_dir}")
  run_name = args.run_name or (
      os.path.basename(run_dir) if run_dir else "manual push"
  )

  kaggle_username = None if args.dry_run else setup_kaggle_credentials()
  if not args.code_only:
    push_denovo_checkpoint(
        kaggle_username, run_dir, working_dir, run_name, args.dry_run
    )
  if not args.checkpoint_only:
    push_code(
        kaggle_username,
        working_dir,
        run_name,
        modules=DENOVO_INFERENCE_MODULES,
        slug=DENOVO_CODE_SLUG,
        stage_subdir="code_upload",
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
  main()