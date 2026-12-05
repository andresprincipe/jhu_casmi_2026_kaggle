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
import json
import os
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
from retrieval import build_candidate_pool, rank_candidates_for_spectrum
from casmi_model_utils import CASMIDataModule
from denovo import DeNovoLightningModel
from kaggle_push import push_checkpoint, push_code, setup_kaggle_credentials

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'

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

def compute_mrr_at_25(val_rows, pool, scorer, msbart_pooler, device, ppm_tol=15.0):
    scorer.eval()
    msbart_pooler.eval()
    reciprocal_ranks = []

    with torch.no_grad():
        for row in val_rows:
            spec_vec = (
                scorer.encode_spectrum(
                    row["msbart_latent"].unsqueeze(0).to(device),
                    row["meta_feats"].unsqueeze(0).to(device),
                )
                .squeeze(0)
                .cpu()
                .numpy()
            )

            preds = rank_candidates_for_spectrum(
                pool=pool,
                spec_query_vec=spec_vec,
                target_neutral_mass=row["neutral_mass"],
                top_k=25,
                ppm_tol=ppm_tol,
            )

            target_smi = row["canonical_smiles"]
            rr = 0.0
            for rank_idx, pred_smi in enumerate(preds, start=1):
                if pred_smi == target_smi:
                    rr = 1.0 / rank_idx
                    break
            reciprocal_ranks.append(rr)

    return float(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1))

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


def save_run_metadata(run_dir, checkpoint_callback, tokenizer, model_params, max_epochs):
    """Write tokenizer.json and model_config.json next to the checkpoints so kaggle_push.py can
    upload the run later without retraining."""
    best_ckpt = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
    if not best_ckpt or not os.path.exists(best_ckpt):
        raise FileNotFoundError('No checkpoint found; training did not produce one.')
    tokenizer.save(os.path.join(run_dir, 'tokenizer.json'))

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
    with open(os.path.join(run_dir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)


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

    run_dir = checkpoint_callback.dirpath
    save_run_metadata(run_dir, checkpoint_callback, tokenizer, model_params, args.max_epochs)

    if args.no_upload:
        print('Skipping Kaggle upload (--no-upload). Push later with: python kaggle_push.py')
        print('Best checkpoint:', checkpoint_callback.best_model_path)
    else:
        push_checkpoint(kaggle_username, run_dir, working_dir, args.run_name)
        push_code(kaggle_username, working_dir, args.run_name)


if __name__ == '__main__':
    main()
