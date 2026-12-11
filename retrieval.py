from dataclasses import dataclass
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors


@dataclass
class CandidatePool:
    canonical_smiles: list[str]
    exact_masses: np.ndarray  # shape: (M,)
    mol_features: np.ndarray  # shape: (M, D_mol), e.g., Morgan FP / embeddings

def build_candidate_pool(smiles_list: list[str], fp_fn) -> CandidatePool:
    """Deduplicate valid canonical SMILES and precompute exact mass + molecular features."""
    seen = set()
    clean_smiles = []
    masses = []
    feats = []

    for smi in smiles_list:
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            continue
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        if c_smi in seen:
            continue
        seen.add(c_smi)
        clean_smiles.append(c_smi)
        masses.append(Descriptors.ExactMolWt(mol))
        feats.append(fp_fn(mol))

    return CandidatePool(
        canonical_smiles=clean_smiles,
        exact_masses=np.asarray(masses, dtype=np.float64),
        mol_features=np.asarray(feats, dtype=np.float32),
    )


def filter_by_precursor_mass(
    pool: CandidatePool,
    target_neutral_mass: float,
    ppm_tol: float = 15.0,
) -> np.ndarray:
    """Return indices of candidates within +/- ppm_tol of target neutral mass."""
    if target_neutral_mass <= 0:
        return np.arange(len(pool.canonical_smiles))
    tol = target_neutral_mass * ppm_tol * 1e-6
    mask = np.abs(pool.exact_masses - target_neutral_mass) <= tol
    idx = np.flatnonzero(mask)
    # Fallback to full pool if mass filter is too strict for a spectrum
    return idx if len(idx) > 0 else np.arange(len(pool.canonical_smiles))


def rank_candidates_for_spectrum(
    pool: CandidatePool,
    spec_query_vec: np.ndarray,
    target_neutral_mass: float,
    top_k: int = 25,
    ppm_tol: float = 15.0,
    extra_smiles: list[str] | None = None,
) -> list[str]:
    """Score mass-filtered pool candidates (plus optional de novo SMILES) and return top_k."""
    cand_idx = filter_by_precursor_mass(pool, target_neutral_mass, ppm_tol=ppm_tol)
    cand_smiles = [pool.canonical_smiles[i] for i in cand_idx]
    cand_feats = pool.mol_features[cand_idx]

    # Cosine similarity assuming L2-normalized vectors
    scores = cand_feats @ spec_query_vec
    order = np.argsort(-scores)

    ranked = []
    seen = set()

    # Optional: prepend or blend de novo candidates if running hybrid mode
    if extra_smiles:
        for raw_smi in extra_smiles:
            mol = Chem.MolFromSmiles(raw_smi)
            if mol is not None:
                c_smi = Chem.MolToSmiles(mol, canonical=True)
                if c_smi not in seen:
                    seen.add(c_smi)
                    ranked.append(c_smi)
                    if len(ranked) == top_k:
                        return ranked

    for idx_in_sub in order:
        c_smi = cand_smiles[idx_in_sub]
        if c_smi not in seen:
            seen.add(c_smi)
            ranked.append(c_smi)
            if len(ranked) == top_k:
                break

    return ranked