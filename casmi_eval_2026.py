"""Compare retrieval checkpoints on a shared validation candidate pool."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
import rdkit.rdBase as rkrb
import torch

from casmi_model_utils import RetrievalLightningModel
from casmi_train_2026 import (
    build_meta_feats,
    canonicalize,
    load_coconut_candidates,
    smiles_to_morgan_fp,
)
from retrieval import CandidatePool, rank_candidates_for_spectrum


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-dir", type=Path, default=Path("./kaggle/working"))
    parser.add_argument(
        "--coconut-dir", type=Path, default=None,
        help="Add local COCONUT candidates to the distractor pool.",
    )
    parser.add_argument(
        "--no-latents-checkpoint", type=Path, default=None,
        help="Explicit checkpoint for the no-latents run.",
    )
    parser.add_argument(
        "--with-latents-checkpoint", type=Path, default=None,
        help="Explicit checkpoint for the with-latents run.",
    )
    return parser.parse_args(argv)


def prep_eval_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "ingest_lib" in out.columns:
        out = out[out["ingest_lib"] != "enveda-180"]
    if "canonical_smiles" not in out.columns:
        out["canonical_smiles"] = out["normalized_smiles"].map(canonicalize)
    return out.dropna(subset=["canonical_smiles"]).reset_index(drop=True)


def pick_checkpoint(run_dir: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    non_last = [p for p in run_dir.rglob("*.ckpt") if not p.name.startswith("last")]
    if non_last:
        return max(non_last, key=lambda p: p.stat().st_mtime)
    all_ckpts = list(run_dir.rglob("*.ckpt"))
    return max(all_ckpts, key=lambda p: p.stat().st_mtime) if all_ckpts else None


def build_unseen_pool(
    train_df: pd.DataFrame, val_df: pd.DataFrame, coconut_smiles: list[str]
) -> CandidatePool:
    target_unique = list(dict.fromkeys(val_df["canonical_smiles"].astype(str)))
    target_set = set(target_unique)
    candidates = coconut_smiles + train_df["canonical_smiles"].astype(str).tolist()
    distractor_unique = [s for s in dict.fromkeys(candidates) if s not in target_set]
    n_distractors = min(2000, len(distractor_unique))
    rng = np.random.default_rng(42)
    distractors = (
        rng.choice(distractor_unique, size=n_distractors, replace=False).tolist()
        if n_distractors else []
    )
    smiles = list(dict.fromkeys(target_unique + distractors))
    if not smiles:
        raise ValueError("The evaluation candidate pool is empty.")

    smi_to_mass = {}
    for df in (val_df, train_df):
        if "precursor_mz" in df.columns:
            masses = pd.to_numeric(df["precursor_mz"], errors="coerce").fillna(0.0) - 1.007276
            for smi, mass in zip(df["canonical_smiles"].astype(str), masses):
                if smi not in smi_to_mass:
                    smi_to_mass[smi] = float(mass)

    mol_features = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        mol_features.append(
            smiles_to_morgan_fp(mol) if mol is not None else np.zeros(2048, dtype=np.float32)
        )
    pool = CandidatePool(
        canonical_smiles=smiles,
        exact_masses=np.array([smi_to_mass.get(s, -1.0) for s in smiles], dtype=np.float64),
        mol_features=np.vstack(mol_features),
    )
    print(
        f"Shared unseen pool ready: {len(smiles)} candidates"
        f" ({len(target_unique)} unique val targets + {len(distractors)} distractors)"
    )
    return pool


def evaluate_checkpoint(
    ckpt_path: Path,
    use_latents: bool,
    device: torch.device,
    val_df: pd.DataFrame,
    val_real_latents: np.ndarray,
    pool: CandidatePool,
) -> dict:
    model = RetrievalLightningModel.load_from_checkpoint(str(ckpt_path), map_location=device)
    model = model.to(device).eval()
    queries_latents = (
        val_real_latents if use_latents else np.zeros_like(val_real_latents, dtype=np.float32)
    )
    val_meta = build_meta_feats(val_df)
    val_masses = (
        pd.to_numeric(val_df["precursor_mz"], errors="coerce").fillna(0.0) - 1.007276
    ).to_numpy(dtype=np.float64)
    targets = val_df["canonical_smiles"].astype(str).tolist()
    reciprocal_ranks = []
    hits_25 = 0

    with torch.no_grad():
        pool_mol_t = torch.as_tensor(pool.mol_features, dtype=torch.float32, device=device)
        projected_pool = CandidatePool(
            canonical_smiles=pool.canonical_smiles,
            exact_masses=pool.exact_masses,
            mol_features=model.encode_molecule(pool_mol_t).cpu().numpy(),
        )
        for i, target in enumerate(targets):
            latent = torch.as_tensor(queries_latents[i], dtype=torch.float32, device=device).unsqueeze(0)
            meta = torch.as_tensor(val_meta[i], dtype=torch.float32, device=device).unsqueeze(0)
            spec_vec = model.encode_spectrum(latent, meta).squeeze(0).cpu().numpy()
            preds = rank_candidates_for_spectrum(
                pool=projected_pool,
                spec_query_vec=spec_vec,
                target_neutral_mass=float(val_masses[i]),
                top_k=25,
                ppm_tol=model.ppm_tol,
            )
            rr = 0.0
            for rank, pred in enumerate(preds, start=1):
                if pred == target:
                    rr = 1.0 / rank
                    hits_25 += 1
                    break
            reciprocal_ranks.append(rr)

    return {
        "ckpt": ckpt_path.name,
        "mrr_at_25": float(np.mean(reciprocal_ranks)),
        "hits_at_25": hits_25,
        "hit_rate_pct": 100.0 * hits_25 / len(val_df),
    }


def main(argv=None):
    args = parse_args(argv)
    RDLogger.logger().setLevel(RDLogger.ERROR)
    rkrb.DisableLog("rdApp.error")

    latents_dir = args.working_dir / "msbart_latents"
    train_path = latents_dir / "train_split.parquet"
    val_path = latents_dir / "val_split.parquet"
    val_latent_path = latents_dir / "val_latents.npy"
    for path in (train_path, val_path, val_latent_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")

    ckpt_root = args.working_dir / "retrieval_checkpoints"
    run_configs = [
        ("msbart_retrieval_no_latents", False, args.no_latents_checkpoint),
        ("msbart_retrieval_with_latents", True, args.with_latents_checkpoint),
    ]
    checkpoints = []
    for run_name, use_latents, explicit_checkpoint in run_configs:
        if explicit_checkpoint is not None and not explicit_checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {explicit_checkpoint}")
        checkpoint = explicit_checkpoint or pick_checkpoint(ckpt_root / run_name)
        if checkpoint is None:
            print(f"[SKIP] No checkpoint found for {run_name} under {ckpt_root / run_name}")
        else:
            checkpoints.append((run_name, use_latents, checkpoint))
    if not checkpoints:
        raise FileNotFoundError(f"No retrieval checkpoints found under {ckpt_root}")

    train_df = prep_eval_df(pd.read_parquet(train_path))
    val_df = prep_eval_df(pd.read_parquet(val_path))
    val_latents = np.load(val_latent_path).astype(np.float32)
    if len(val_latents) != len(val_df):
        raise ValueError(f"Latent count ({len(val_latents)}) != val rows ({len(val_df)})")
    if val_df.empty:
        raise ValueError("No validation rows remain after preprocessing.")

    if args.coconut_dir is not None:
        coconut_smiles, _ = load_coconut_candidates(str(args.coconut_dir))
    else:
        coconut_smiles = []
        print("No COCONUT directory supplied; using training SMILES as distractors.")
    pool = build_unseen_pool(train_df, val_df, coconut_smiles)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for run_name, use_latents, checkpoint in checkpoints:
        metrics = evaluate_checkpoint(checkpoint, use_latents, device, val_df, val_latents, pool)
        results.append(metrics)
        print(
            f"[{run_name} | {metrics['ckpt']}] MRR@25={metrics['mrr_at_25']:.4f} | "
            f"Hits@25={metrics['hits_at_25']}/{len(val_df)} ({metrics['hit_rate_pct']:.1f}%)"
        )

    if len(results) == 2:
        no_lat, with_lat = results
        delta_mrr = with_lat["mrr_at_25"] - no_lat["mrr_at_25"]
        delta_hits = with_lat["hits_at_25"] - no_lat["hits_at_25"]
        print(
            f"\nComparison (with_latents - no_latents): ΔMRR@25 = {delta_mrr:+.4f} |"
            f" ΔHits@25 = {delta_hits:+d}"
        )


if __name__ == "__main__":
    main()
