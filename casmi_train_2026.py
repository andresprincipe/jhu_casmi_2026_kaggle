import argparse
import os
import pickle
import shutil
import sys
import kagglehub
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
import rdkit.rdBase as rkrb
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from casmi_model_utils import CASMIRetrievalDataset, RetrievalLightningModel
from retrieval import build_candidate_pool
from retrieval import CandidatePool

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCONUT_DATASET = "prvsiyan/coconut-casmi26-candidates"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="msbart_retrieval_alt")
    parser.add_argument("--max-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ppm-tol", type=float, default=15.0)
    parser.add_argument("--working-dir", default="./kaggle/working")
    parser.add_argument("--train-latents-path", required=True)
    parser.add_argument("--val-latents-path", required=True)
    parser.add_argument("--train-parquet", default=None)
    parser.add_argument("--val-parquet", default=None)
    parser.add_argument(
        "--coconut-dir",
        default=None,
        help="Path to prvsiyan/coconut-casmi26-candidates dataset directory.",
    )
    parser.add_argument(
        "--download-coconut",
        action="store_true",
        help="Download prvsiyan/coconut-casmi26-candidates via kagglehub if not already present.",
    )
    parser.add_argument(
        "--pool-cache",
        default=None,
        help="Optional path to cache candidate pool arrays.",
    )
    parser.add_argument(
        "--no-latents",
        action="store_true",
        help="Zero out loaded MS-BART latents for a matched no-latent baseline.",
    )
    args, _ = parser.parse_known_args()
    return args


def select_device():
    if torch.cuda.is_available():
        return "cuda", 1
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", 1
    return "cpu", 1


def resolve_runtime_config(accelerator: str):
    is_mps = accelerator == "mps"
    num_workers = 0 if is_mps else 2
    enable_progress_bar = is_mps
    return num_workers, enable_progress_bar


def smiles_to_morgan_fp(mol, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def canonicalize(smi: str) -> str | None:
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def build_meta_feats(df: pd.DataFrame) -> np.ndarray:
    mz = pd.to_numeric(df["precursor_mz"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    log_mz = np.log1p(np.clip(mz, 0.0, None))
    norm_mz = mz / 1000.0
    return np.stack([norm_mz, log_mz], axis=1)


def resolve_coconut_dir(coconut_dir: str | None, working_dir: str, download: bool = False) -> str | None:
    """Resolve local COCONUT directory or download from Kaggle via kagglehub."""
    if coconut_dir and os.path.isdir(coconut_dir):
        return coconut_dir

    default_coconut_dir = os.path.join(working_dir, "coconut-casmi26-candidates")
    if os.path.isdir(default_coconut_dir):
        return default_coconut_dir

    if download or coconut_dir:
        downloaded_path = kagglehub.dataset_download(COCONUT_DATASET)
        os.makedirs(default_coconut_dir, exist_ok=True)
        for fname in os.listdir(downloaded_path):
            src = os.path.join(downloaded_path, fname)
            dst = os.path.join(default_coconut_dir, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        return default_coconut_dir

    return None

def load_coconut_candidates(coconut_dir: str) -> tuple[list[str], np.ndarray]:
  """Load SMILES and neutral monoisotopic masses from prvsiyan/coconut-casmi26-candidates."""
  meta_path = os.path.join(coconut_dir, "coco_meta.pkl")
  mass_path = os.path.join(coconut_dir, "coco_mass.npy")

  with open(meta_path, "rb") as f:
    meta = pickle.load(f)
  masses = np.load(mass_path, allow_pickle=True)

  if isinstance(meta, dict):
    raw_smiles = meta.get("smiles")
  else:
    raw_smiles = getattr(meta, "smiles", None)

  if raw_smiles is None:
    raise KeyError(
        f"Could not find 'smiles' in coco_meta.pkl; available keys/attrs: "
        f"{list(meta.keys()) if isinstance(meta, dict) else dir(meta)}"
    )

  smiles_list = []
  mass_list = []
  for smi, mass in zip(raw_smiles, masses):
    canon = canonicalize(smi)
    if canon is not None:
      smiles_list.append(canon)
      mass_list.append(float(mass))

  return smiles_list, np.asarray(mass_list, dtype=np.float64)

def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "ingest_lib" in df.columns:
        df = df[df["ingest_lib"] != "enveda-180"]
    df["canonical_smiles"] = df["normalized_smiles"].map(canonicalize)
    return df.dropna(subset=["canonical_smiles"]).reset_index(drop=True)


def load_splits(
    working_dir: str,
    train_parquet_path: str | None = None,
    val_parquet_path: str | None = None,
):
    if train_parquet_path and val_parquet_path:
        train_df = _prepare_df(pd.read_parquet(train_parquet_path))
        val_df = _prepare_df(pd.read_parquet(val_parquet_path))
        return train_df, val_df

    comp_dir = kagglehub.competition_download(COMPETITION)
    os.makedirs(working_dir, exist_ok=True)
    for name in ("train.parquet", "test.parquet", "sample_submission.csv"):
        src = os.path.join(comp_dir, name)
        dst = os.path.join(working_dir, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)

    needed = ["ingest_lib", "inchikey14", "normalized_smiles", "precursor_mz"]
    all_df = pd.read_parquet(
        os.path.join(working_dir, "train.parquet"),
        columns=needed,
        filters=[("ingest_lib", "!=", "enveda-180")],
    )
    all_df["canonical_smiles"] = all_df["normalized_smiles"].map(canonicalize)
    all_df = all_df.dropna(subset=["canonical_smiles"]).reset_index(drop=True)

    structs = all_df["inchikey14"].unique().tolist()
    train_structs, val_structs = train_test_split(structs, test_size=500, random_state=0)
    train_df = all_df[all_df["inchikey14"].isin(train_structs)].reset_index(drop=True)
    val_df = (
        all_df[all_df["inchikey14"].isin(val_structs)]
        .drop_duplicates(subset=["inchikey14"], keep="first")
        .reset_index(drop=True)
    )
    return train_df, val_df


def main():
    args = parse_args()
    RDLogger.logger().setLevel(RDLogger.ERROR)
    rkrb.DisableLog("rdApp.error")

    accelerator, devices = select_device()
    num_workers, enable_progress_bar = resolve_runtime_config(accelerator)

    train_df, val_df = load_splits(
        args.working_dir,
        train_parquet_path=args.train_parquet,
        val_parquet_path=args.val_parquet,
    )

    train_latents = np.load(args.train_latents_path).astype(np.float32)
    val_latents = np.load(args.val_latents_path).astype(np.float32)
    if args.no_latents:
        train_latents = np.zeros_like(train_latents)
        val_latents = np.zeros_like(val_latents)
    assert len(train_latents) == len(train_df), "train_latents length mismatch"
    assert len(val_latents) == len(val_df), "val_latents length mismatch"

    train_meta = build_meta_feats(train_df)
    val_meta = build_meta_feats(val_df)

    # Candidate pool built from unique training SMILES + COCONUT candidates
    pool_smiles = train_df["canonical_smiles"].tolist()
    coconut_dir = resolve_coconut_dir(
        coconut_dir=args.coconut_dir,
        working_dir=args.working_dir,
        download=args.download_coconut,
    )
    if coconut_dir:
        coconut_smiles, _ = load_coconut_candidates(coconut_dir)
        pool_smiles.extend(coconut_smiles)
        print(
            f"[COCONUT] Loaded {len(coconut_smiles)} canonical SMILES from {coconut_dir}",
            flush=True,
        )
    else:
        print(
            "[COCONUT] No COCONUT directory found or downloaded; using train_df SMILES only.",
            flush=True,
        )

    dedup_pool_smiles = list(dict.fromkeys(pool_smiles))
    pool = build_candidate_pool(dedup_pool_smiles, fp_fn=smiles_to_morgan_fp)

    smi_to_feat = dict(zip(pool.canonical_smiles, pool.mol_features))
    mol_feat_dim = pool.mol_features.shape[1]

    train_mol_feats = np.stack(
        [smi_to_feat.get(s, np.zeros(mol_feat_dim, dtype=np.float32)) for s in train_df["canonical_smiles"]]
    )
    val_mol_feats = np.stack(
        [smi_to_feat.get(s, np.zeros(mol_feat_dim, dtype=np.float32)) for s in val_df["canonical_smiles"]]
    )

    # Approximate neutral mass from [M+H]+ if adduct column is absent
    train_masses = (pd.to_numeric(train_df["precursor_mz"], errors="coerce").fillna(0.0) - 1.007276).to_numpy()
    val_masses = (pd.to_numeric(val_df["precursor_mz"], errors="coerce").fillna(0.0) - 1.007276).to_numpy()

    train_ds = CASMIRetrievalDataset(
        msbart_latents=train_latents,
        meta_feats=train_meta,
        mol_features=train_mol_feats,
        neutral_masses=train_masses,
        canonical_smiles=train_df["canonical_smiles"].tolist(),
    )
    val_ds = CASMIRetrievalDataset(
        msbart_latents=val_latents,
        meta_feats=val_meta,
        mol_features=val_mol_feats,
        neutral_masses=val_masses,
        canonical_smiles=val_df["canonical_smiles"].tolist(),
    )

    val_rows = [
        {
            "msbart_latent": val_latents[i],
            "meta_feats": val_meta[i],
            "neutral_mass": float(val_masses[i]),
            "canonical_smiles": val_df["canonical_smiles"].iloc[i],
        }
        for i in range(len(val_df))
    ]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    model = RetrievalLightningModel(
        msbart_latent_dim=train_latents.shape[1],
        meta_dim=train_meta.shape[1],
        mol_feat_dim=mol_feat_dim,
        lr=args.lr,
        candidate_pool=pool,
        val_rows=val_rows,
        ppm_tol=args.ppm_tol,
    )

    ckpt_dir = os.path.join(args.working_dir, "retrieval_checkpoints", args.run_name)
    ckpt_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        monitor="val_mrr_at_25",
        mode="max",
        save_top_k=0, # uses last checkpoint, set to 1 for best
        save_last=True,
        filename="{epoch}-{val_mrr_at_25:.4f}",
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        callbacks=[ckpt_cb],
        enable_progress_bar=enable_progress_bar,
        log_every_n_steps=50,
    )

    pool_set = set(pool.canonical_smiles)
    val_targets = val_df["canonical_smiles"].tolist()
    in_pool_mask = [s in pool_set for s in val_targets]
    n_in_pool = sum(in_pool_mask)
    pct_in_pool = (100.0 * n_in_pool / len(val_targets)) if val_targets else 0.0
    unique_val_targets = set(val_targets)
    n_unique_in_pool = len(unique_val_targets & pool_set)

    print(
        f"[POOL OVERLAP] pool_size={len(pool.canonical_smiles)} | "
        f"val_rows_in_pool={n_in_pool}/{len(val_targets)} ({pct_in_pool:.2f}%) | "
        f"unique_val_smiles_in_pool={n_unique_in_pool}/{len(unique_val_targets)}",
        flush=True,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print("Best checkpoint:", ckpt_cb.best_model_path)


if __name__ == "__main__":
    main()