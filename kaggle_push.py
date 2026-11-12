"""Push the latest CASMI 2026 inference code and checkpoint files to Kaggle datasets.

Standalone: only needs `kagglehub` (no torch/lightning), so it can run anywhere the
checkpoints are available. Two datasets are created/versioned:

  * <user>/casmi26-denovo-checkpoint: best.ckpt, last.ckpt, tokenizer.json, model_config.json
  * <user>/casmi26-denovo-code: denovo.py, casmi_model_utils.py, casmi_processing.py

The checkpoint files come from <working-dir>/model_checkpoints/<run-name>/. Without --run-name
the most recently modified run is used. tokenizer.json and model_config.json are written into
that directory by casmi_train_2026.py after training.

Usage:
    python kaggle_push.py                      # push code + latest run's checkpoint
    python kaggle_push.py --code-only          # push only the inference modules
    python kaggle_push.py --checkpoint-only    # push only the checkpoint files
    python kaggle_push.py --run-name my_run    # push a specific run
    python kaggle_push.py --dry-run            # stage files locally, upload nothing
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

CHECKPOINT_DATASET_SLUG = 'casmi26-denovo-checkpoint'
CODE_DATASET_SLUG = 'casmi26-denovo-code'
INFERENCE_MODULES = ['denovo.py', 'casmi_model_utils.py', 'casmi_processing.py']
RUN_METADATA_FILES = ['tokenizer.json', 'model_config.json']


def setup_kaggle_credentials():
    """Make sure ~/.kaggle/kaggle.json exists and return the Kaggle username.

    Checks the local script directory (REPO_DIR) first, then existing ~/.kaggle/kaggle.json,
    KAGGLE_USERNAME/KAGGLE_KEY env vars, Colab secrets, or a hidden prompt.
    """
    kaggle_path = os.path.expanduser('~/.kaggle/kaggle.json')
    local_kaggle_path = os.path.join(REPO_DIR, 'kaggle.json')

    if os.path.exists(local_kaggle_path):
        os.makedirs(os.path.dirname(kaggle_path), exist_ok=True)
        shutil.copy(local_kaggle_path, kaggle_path)
        os.chmod(kaggle_path, 0o600)
        print(f'Found local kaggle.json in {REPO_DIR} and copied it to {kaggle_path}')

    def read_valid():
        try:
            with open(kaggle_path) as f:
                data = json.load(f)
            return data if 'username' in data and 'key' in data else None
        except (OSError, ValueError):
            return None

    creds = read_valid()
    if creds is None:
        username = os.environ.get('KAGGLE_USERNAME')
        key = os.environ.get('KAGGLE_KEY')
        if not (username and key) and 'google.colab' in sys.modules:
            try:
                from google.colab import userdata
                username, key = userdata.get('KAGGLE_USERNAME'), userdata.get('KAGGLE_KEY')
            except Exception:
                username = key = None
        if username and key:
            creds = {'username': username, 'key': key}
        else:
            print(f"Error: No 'kaggle.json' found in the current directory ({REPO_DIR}) or ~/.kaggle/.")
            can_prompt = 'google.colab' in sys.modules or bool(sys.stdin and sys.stdin.isatty())
            if not can_prompt:
                raise RuntimeError(
                    f"No Kaggle credentials found. Please place 'kaggle.json' in {REPO_DIR}, "
                    "set KAGGLE_USERNAME and KAGGLE_KEY, or run with %run."
                )
            print('Paste your kaggle.json contents, e.g. {"username":"your_user","key":"your_api_key"}')
            creds = json.loads(getpass.getpass('Paste kaggle.json content (hidden): ').strip())
        os.makedirs(os.path.dirname(kaggle_path), exist_ok=True)
        with open(kaggle_path, 'w') as f:
            json.dump(creds, f)
    os.chmod(kaggle_path, 0o600)
    print('Kaggle credentials ready.')
    return creds['username']


def upload_to_kaggle(handle, directory, version_notes):
    """Upload a dataset, hiding tqdm's cursor-control codes that render as blank lines."""
    import kagglehub

    stderr_buffer = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr_buffer):
            kagglehub.dataset_upload(handle, directory, version_notes=version_notes)
    finally:
        text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', stderr_buffer.getvalue())
        lines = [
            line.strip()
            for line in text.replace('\r', '\n').splitlines()
            if line.strip() and not re.match(r'Uploading:\s+\d+%', line.strip())
        ]
        if lines:
            print('\n'.join(lines))
    print(f'Uploaded: https://www.kaggle.com/datasets/{handle}')


def find_latest_run_dir(working_dir, run_name=None):
    """Return the checkpoint directory of run_name, or of the most recently modified run."""
    root = os.path.join(working_dir, 'model_checkpoints')
    if run_name:
        run_dir = os.path.join(root, run_name)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f'No checkpoint directory for run {run_name!r}: {run_dir}')
        return run_dir

    candidates = []
    if os.path.isdir(root):
        for name in os.listdir(root):
            path = os.path.join(root, name)
            ckpts = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.ckpt')] \
                if os.path.isdir(path) else []
            if ckpts:
                candidates.append((max(os.path.getmtime(c) for c in ckpts), path))
    if not candidates:
        raise FileNotFoundError(f'No runs with .ckpt files found under {root}. Train first, or pass --working-dir.')
    return max(candidates)[1]


def stage_checkpoint_dataset(run_dir, upload_dir):
    """Copy best.ckpt, last.ckpt (if present), tokenizer.json and model_config.json into upload_dir."""
    missing = [f for f in RUN_METADATA_FILES if not os.path.exists(os.path.join(run_dir, f))]
    if missing:
        raise FileNotFoundError(
            f'{", ".join(missing)} not found in {run_dir}. These are written by casmi_train_2026.py '
            'after training; re-run training to regenerate them.'
        )
    with open(os.path.join(run_dir, 'model_config.json')) as f:
        config = json.load(f)

    best_name = config.get('source_checkpoint')
    best_path = os.path.join(run_dir, best_name) if best_name else None
    if not best_path or not os.path.exists(best_path):
        raise FileNotFoundError(f'Best checkpoint {best_name!r} listed in model_config.json not found in {run_dir}.')

    shutil.rmtree(upload_dir, ignore_errors=True)
    os.makedirs(upload_dir)
    shutil.copy(best_path, os.path.join(upload_dir, 'best.ckpt'))
    last_path = os.path.join(run_dir, 'last.ckpt')
    if os.path.exists(last_path):
        shutil.copy(last_path, os.path.join(upload_dir, 'last.ckpt'))
    for name in RUN_METADATA_FILES:
        shutil.copy(os.path.join(run_dir, name), os.path.join(upload_dir, name))

    for name in sorted(os.listdir(upload_dir)):
        print(f'{name}: {os.path.getsize(os.path.join(upload_dir, name)) / 1e6:.6f} MB')
    return config


def stage_code_dataset(code_dir):
    shutil.rmtree(code_dir, ignore_errors=True)
    os.makedirs(code_dir)
    for module_name in INFERENCE_MODULES:
        shutil.copy(os.path.join(REPO_DIR, module_name), os.path.join(code_dir, module_name))


def push_checkpoint(kaggle_username, run_dir, working_dir, run_name, dry_run=False):
    upload_dir = os.path.join(working_dir, 'checkpoint_upload')
    config = stage_checkpoint_dataset(run_dir, upload_dir)
    if dry_run:
        print(f'[dry-run] Staged checkpoint dataset in {upload_dir}; not uploading.')
        return
    notes = f'{run_name}: {config.get("monitor")}={config.get("best_score")}'
    upload_to_kaggle(f'{kaggle_username}/{CHECKPOINT_DATASET_SLUG}', upload_dir, notes)
    print(f'In a Kaggle notebook the files appear under /kaggle/input/{CHECKPOINT_DATASET_SLUG}/')


def push_code(kaggle_username, working_dir, run_name, dry_run=False):
    code_dir = os.path.join(working_dir, 'code_upload')
    stage_code_dataset(code_dir)
    if dry_run:
        print(f'[dry-run] Staged code dataset in {code_dir}: {", ".join(INFERENCE_MODULES)}; not uploading.')
        return
    upload_to_kaggle(f'{kaggle_username}/{CODE_DATASET_SLUG}', code_dir, f'{run_name}: inference modules')
    print(f'In a Kaggle notebook the files appear under /kaggle/input/{CODE_DATASET_SLUG}/')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-name', default=None,
                        help='Run under <working-dir>/model_checkpoints/ to push (default: most recent).')
    parser.add_argument('--working-dir', default=os.path.join(REPO_DIR, 'kaggle', 'working'))
    only = parser.add_mutually_exclusive_group()
    only.add_argument('--code-only', action='store_true', help='Push only the inference modules.')
    only.add_argument('--checkpoint-only', action='store_true', help='Push only the checkpoint files.')
    parser.add_argument('--dry-run', action='store_true', help='Stage the upload folders but do not upload.')
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    working_dir = os.path.abspath(args.working_dir)

    run_dir = None
    if not args.code_only:
        run_dir = find_latest_run_dir(working_dir, args.run_name)
        print(f'Using run directory: {run_dir}')
    run_name = args.run_name or (os.path.basename(run_dir) if run_dir else 'manual push')

    kaggle_username = None if args.dry_run else setup_kaggle_credentials()
    if not args.code_only:
        push_checkpoint(kaggle_username, run_dir, working_dir, run_name, args.dry_run)
    if not args.checkpoint_only:
        push_code(kaggle_username, working_dir, run_name, args.dry_run)


if __name__ == '__main__':
    main()
