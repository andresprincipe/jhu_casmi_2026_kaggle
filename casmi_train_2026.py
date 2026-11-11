"""Train the CASMI 2026 de novo model and upload the results to Kaggle.

Script version of casmi_train_2026.ipynb, meant to run on Google Colab (GPU runtime).

Colab usage (from a cell, after cloning the repo and installing requirements.txt):

    %cd jhu_casmi_2026_kaggle
    %run casmi_train_2026.py

`%run` executes in the notebook kernel, so Colab secrets and the Kaggle credential
prompt both work. `!python casmi_train_2026.py` also works if Kaggle credentials are
provided through the KAGGLE_USERNAME / KAGGLE_KEY environment variables or an
existing ~/.kaggle/kaggle.json.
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

import pandas as pd
import torch
import lightning as L
from lightning.pytorch import loggers
from lightning.pytorch.callbacks import TQDMProgressBar
from sklearn.model_selection import train_test_split
from rdkit import RDLogger
import rdkit.rdBase as rkrb

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from casmi_processing import process_spectra, train_bpe_tokenizer, tokenize_df_smiles
from casmi_model_utils import CASMIDataModule
from denovo import DeNovoLightningModel

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
CHECKPOINT_DATASET_SLUG = 'casmi26-denovo-checkpoint'
CODE_DATASET_SLUG = 'casmi26-denovo-code'
INFERENCE_MODULES = ['denovo.py', 'casmi_model_utils.py', 'casmi_processing.py']

# Data processing params. MAX_LEN is 128 (not 512): batches are padded to their longest spectrum,
# and 512 OOMs a 14.5 GB T4 at batch 128 while 128 needs ~6.4 GB. Peaks are sorted by intensity
# before truncation, so every peak is kept for ~89.5% of spectra.
MAX_LEN = 128
BPE_PAD_ID = 0
BPE_BOS_ID = 1
BPE_EOS_ID = 2
VOCAB_SIZE = 512
BATCH_SIZE = 128

# Cap the training set so a Colab session finishes (~840 ms/step on a T4 at batch 128, so 200k
# spectra is ~22 minutes per epoch). Set to None to use everything (~2.5 hours per epoch).
MAX_TRAIN_SPECTRA = None

EMBED_DIM = 768
DIM_FEEDFORWARD = 3072
DROPOUT = 0.1
ENCODER_N_HEADS = 12
ENCODER_N_LAYERS = 6
ENCODER_ACTIVATION = 'gelu'
DECODER_N_HEADS = 12
DECODER_N_LAYERS = 6
DECODER_ACTIVATION = 'gelu'
N_SAMPLES_VAL = 10
N_SAMPLES_PRED = 25
LEARNING_RATE = 5e-5

CHECKPOINT_METRIC_TO_MONITOR = 'val_tanimoto'
CHECKPOINT_MONITOR_MODE = 'max'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-name', default='tutorial_notebook')
    parser.add_argument('--max-epochs', type=int, default=1)
    parser.add_argument('--working-dir', default='./kaggle/working')
    parser.add_argument('--no-upload', action='store_true',
                        help='Train only; skip uploading the checkpoint and code datasets to Kaggle.')
    # parse_known_args ignores extra arguments injected by notebook kernels.
    args, _ = parser.parse_known_args()
    return args


def select_device():
    if torch.cuda.is_available():
        print(f'Using CUDA: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})')
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print('Using Apple Silicon GPU (MPS)')
        return 'mps'
    print('Using CPU')
    return 'cpu'


def setup_kaggle_credentials():
    """Make sure ~/.kaggle/kaggle.json exists and return the Kaggle username.

    Checks the local script directory (REPO_DIR) first, then existing ~/.kaggle/kaggle.json,
    KAGGLE_USERNAME/KAGGLE_KEY env vars, Colab secrets, or a hidden prompt.
    """
    kaggle_path = os.path.expanduser('~/.kaggle/kaggle.json')
    local_kaggle_path = os.path.join(REPO_DIR, 'kaggle.json')

    # If kaggle.json exists in the current script directory, copy it to the target location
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
            # Inform the user if kaggle.json was expected in the current directory but wasn't found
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

def load_data(working_dir):
    import kagglehub

    comp_dir = kagglehub.competition_download(COMPETITION)
    os.makedirs(working_dir, exist_ok=True)
    print('Copying competition files to local workspace...')
    for name in ('train.parquet', 'test.parquet', 'sample_submission.csv'):
        shutil.copy(os.path.join(comp_dir, name), os.path.join(working_dir, name))

    needed = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz',
              'ms2_mzs', 'ms2_normalized_intensities']
    all_df = pd.read_parquet(os.path.join(working_dir, 'train.parquet'), columns=needed,
                             filters=[('ingest_lib', '!=', 'enveda-180')])

    # Split by structure so no molecule appears in both train and val.
    all_structs = all_df.inchikey14.unique().tolist()
    train_structs, val_structs = train_test_split(all_structs, test_size=500, random_state=0)
    train_df = all_df[all_df.inchikey14.isin(train_structs)]
    val_df = all_df[all_df.inchikey14.isin(val_structs)]

    if MAX_TRAIN_SPECTRA is not None and len(train_df) > MAX_TRAIN_SPECTRA:
        train_df = train_df.sample(n=MAX_TRAIN_SPECTRA, random_state=0)

    # One spectrum per val structure: validation generates autoregressively with no KV cache,
    # so validating every spectrum costs more than the training epoch itself.
    val_df = val_df.drop_duplicates(subset=['inchikey14'], keep='first')
    test_df = pd.read_parquet(os.path.join(working_dir, 'test.parquet'))
    print('split: spectra count, structure count')
    print('train:', len(train_df), train_df.inchikey14.nunique())
    print('val:', len(val_df), val_df.inchikey14.nunique())
    return train_df, val_df, test_df


def build_model_params(tokenizer):
    return {
        'peak_embedder': {'d_model': EMBED_DIM, 'dropout': DROPOUT},
        'spectrum_encoder': {
            'embed_dim': EMBED_DIM,
            'n_heads': ENCODER_N_HEADS,
            'n_layers': ENCODER_N_LAYERS,
            'dim_feedforward': DIM_FEEDFORWARD,
            'dropout': DROPOUT,
            'activation': ENCODER_ACTIVATION,
        },
        'smiles_decoder': {
            'embed_dim': EMBED_DIM,
            'vocab_size': VOCAB_SIZE,
            'n_layers': DECODER_N_LAYERS,
            'n_heads': DECODER_N_HEADS,
            'pad_token_id': BPE_PAD_ID,
            'bos_token_id': BPE_BOS_ID,
            'eos_token_id': BPE_EOS_ID,
            'dim_feedforward': DIM_FEEDFORWARD,
            'dropout': DROPOUT,
            'activation': DECODER_ACTIVATION,
            'validate_n_samples': N_SAMPLES_VAL,
            'predict_n_samples': N_SAMPLES_PRED,
        },
        'optimizer': {'lr': LEARNING_RATE},
        'tokenizer': tokenizer,
    }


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


def upload_results(working_dir, run_name, kaggle_username, checkpoint_callback,
                   tokenizer, model_params, max_epochs):
    best_ckpt = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
    if not best_ckpt or not os.path.exists(best_ckpt):
        raise FileNotFoundError('No checkpoint found; training did not produce one.')

    # Checkpoint dataset: weights plus everything needed to rebuild the model at inference time.
    upload_dir = os.path.join(working_dir, 'checkpoint_upload')
    shutil.rmtree(upload_dir, ignore_errors=True)
    os.makedirs(upload_dir)
    shutil.copy(best_ckpt, os.path.join(upload_dir, 'best.ckpt'))
    last_ckpt = checkpoint_callback.last_model_path
    if last_ckpt and os.path.exists(last_ckpt):
        shutil.copy(last_ckpt, os.path.join(upload_dir, 'last.ckpt'))
    tokenizer.save(os.path.join(upload_dir, 'tokenizer.json'))

    score = checkpoint_callback.best_model_score
    config = {
        **{k: v for k, v in model_params.items() if k != 'tokenizer'},
        'max_len': MAX_LEN,
        'training': {
            'max_epochs': max_epochs,
            'batch_size': BATCH_SIZE,
            'max_train_spectra': MAX_TRAIN_SPECTRA,
            'accumulate_grad_batches': 3,
            'check_val_every_n_epoch': 1,
            'num_sanity_val_steps': 2,
        },
        'monitor': CHECKPOINT_METRIC_TO_MONITOR,
        'best_score': float(score) if score is not None else None,
        'source_checkpoint': os.path.basename(best_ckpt),
    }
    with open(os.path.join(upload_dir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    for name in sorted(os.listdir(upload_dir)):
        print(f'{name}: {os.path.getsize(os.path.join(upload_dir, name)) / 1e6:.6f} MB')

    checkpoint_handle = f'{kaggle_username}/{CHECKPOINT_DATASET_SLUG}'
    upload_to_kaggle(checkpoint_handle, upload_dir,
                     f'{run_name}: {CHECKPOINT_METRIC_TO_MONITOR}={config["best_score"]}')
    print(f'In a Kaggle notebook the files appear under /kaggle/input/{CHECKPOINT_DATASET_SLUG}/')

    # Code dataset: the modules needed to run inference without cloning the repo.
    code_dir = os.path.join(working_dir, 'code_upload')
    shutil.rmtree(code_dir, ignore_errors=True)
    os.makedirs(code_dir)
    for module_name in INFERENCE_MODULES:
        shutil.copy(os.path.join(REPO_DIR, module_name), os.path.join(code_dir, module_name))
    code_handle = f'{kaggle_username}/{CODE_DATASET_SLUG}'
    upload_to_kaggle(code_handle, code_dir, f'{run_name}: inference modules')
    print(f'In a Kaggle notebook the files appear under /kaggle/input/{CODE_DATASET_SLUG}/')


def main():
    args = parse_args()
    working_dir = args.working_dir
    accelerator = select_device()
    kaggle_username = setup_kaggle_credentials()

    # Many generated SMILES are invalid during validation; silence RDKit's error logging.
    RDLogger.logger().setLevel(RDLogger.ERROR)
    rkrb.DisableLog('rdApp.error')

    train_df, val_df, test_df = load_data(working_dir)

    print('processing spectra...')
    train_df = process_spectra(train_df, max_len=MAX_LEN)
    val_df = process_spectra(val_df, max_len=MAX_LEN)

    print('training bpe...')
    tokenizer = train_bpe_tokenizer(
        list(train_df.normalized_smiles.unique()),
        vocab_size=VOCAB_SIZE, pad_id=BPE_PAD_ID, bos_id=BPE_BOS_ID, eos_id=BPE_EOS_ID,
    )
    print('processing smiles...')
    train_df = tokenize_df_smiles(train_df, tokenizer=tokenizer)
    val_df = tokenize_df_smiles(val_df, tokenizer=tokenizer)

    datamodule = CASMIDataModule(batch_size=BATCH_SIZE, train=train_df, val=val_df, test=test_df)
    datamodule.setup('fit')

    model_params = build_model_params(tokenizer)
    model = DeNovoLightningModel(model_params)
    if accelerator == 'cpu':
        model = model.float()

    checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=os.path.join(working_dir, 'model_checkpoints', args.run_name),
        monitor=CHECKPOINT_METRIC_TO_MONITOR,
        mode=CHECKPOINT_MONITOR_MODE,
        every_n_epochs=1,
        save_top_k=5,
        save_last=True,
        filename=f'{{epoch}}-{{step}}-{{{CHECKPOINT_METRIC_TO_MONITOR}:.3f}}',
    )
    logger = loggers.TensorBoardLogger(
        save_dir=os.path.join(working_dir, 'lightning_logs'), name=args.run_name,
    )

    bf16_supported = accelerator == 'cuda' and torch.cuda.is_bf16_supported()
    precision = 'bf16-mixed' if bf16_supported else ('16-mixed' if accelerator == 'cuda' else '32')

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        devices=1,
        accelerator=accelerator,
        precision=precision,
        enable_progress_bar=True,
        log_every_n_steps=100,
        check_val_every_n_epoch=1,
        accumulate_grad_batches=3,
        logger=[logger],
        callbacks=[checkpoint_callback, TQDMProgressBar(refresh_rate=10)],
        num_sanity_val_steps=2,
    )
    trainer.fit(model, datamodule=datamodule, weights_only=False)

    if args.no_upload:
        print('Skipping Kaggle upload (--no-upload).')
        print('Best checkpoint:', checkpoint_callback.best_model_path)
    else:
        upload_results(working_dir, args.run_name, kaggle_username, checkpoint_callback,
                       tokenizer, model_params, args.max_epochs)


if __name__ == '__main__':
    main()
