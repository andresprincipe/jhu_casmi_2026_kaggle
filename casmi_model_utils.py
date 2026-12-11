import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import lightning as L

from retrieval import CandidatePool, rank_candidates_for_spectrum


class MSBARTLatentExtractor(nn.Module):
    """Extracts and fuses multi-layer MS-BART encoder representations into a fixed vector."""

    def __init__(self, msbart_model, num_layers_to_fuse: int = 3, freeze: bool = True):
        super().__init__()
        self.msbart_model = msbart_model
        self.num_layers = num_layers_to_fuse
        if freeze:
            for p in self.msbart_model.parameters():
                p.requires_grad = False
            self.msbart_model.eval()

        hidden_size = getattr(
            getattr(msbart_model, "config", None),
            "d_model",
            getattr(getattr(msbart_model, "config", None), "hidden_size", 768),
        )
        self.layer_weights = nn.Parameter(torch.ones(num_layers_to_fuse) / num_layers_to_fuse)
        self.out_dim = hidden_size * 2
        self.norm = nn.LayerNorm(self.out_dim)

    def pool_hidden_states(
        self,
        encoder_hidden_states: tuple[torch.Tensor, ...],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # encoder_hidden_states: tuple of (B, T, H)
        selected = torch.stack(encoder_hidden_states[-self.num_layers :], dim=0)  # (L, B, T, H)
        weights = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        fused = (selected * weights).sum(dim=0)  # (B, T, H)

        mask = attention_mask.unsqueeze(-1).to(fused.dtype)  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (fused * mask).sum(dim=1) / denom

        masked_for_max = fused.masked_fill(mask == 0, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        # Guard all-masked rows
        max_pool = torch.where(
            mask.sum(dim=1) > 0,
            max_pool,
            torch.zeros_like(max_pool),
        )
        return self.norm(torch.cat([mean_pool, max_pool], dim=-1))

    @torch.no_grad()
    def encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run MS-BART encoder on tokenized spectra and return pooled latents (B, 2*H)."""
        encoder = getattr(self.msbart_model, "get_encoder", lambda: self.msbart_model)()
        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = getattr(outputs, "last_hidden_state", None)
        all_states = getattr(outputs, "hidden_states", None)
        if all_states is not None and len(all_states) > 0:
            return self.pool_hidden_states(all_states, attention_mask)
        if hidden_states is not None:
            return self.pool_hidden_states((hidden_states,), attention_mask)
        raise RuntimeError("MS-BART encoder did not return hidden states.")


class CASMIRetrievalDataset(Dataset):
    """Dataset yielding MS-BART latents, metadata features, and target molecule features."""

    def __init__(
        self,
        msbart_latents: np.ndarray,   # (N, D_latent)
        meta_feats: np.ndarray,        # (N, D_meta)
        mol_features: np.ndarray,      # (N, D_mol) aligned with each spectrum's true SMILES
        neutral_masses: np.ndarray,    # (N,)
        canonical_smiles: list[str],   # length N
    ):
        self.msbart_latents = np.asarray(msbart_latents, dtype=np.float32)
        self.meta_feats = np.asarray(meta_feats, dtype=np.float32)
        self.mol_features = np.asarray(mol_features, dtype=np.float32)
        self.neutral_masses = np.asarray(neutral_masses, dtype=np.float64)
        self.canonical_smiles = list(canonical_smiles)

    def __len__(self) -> int:
        return len(self.canonical_smiles)

    def __getitem__(self, idx: int) -> dict:
        return {
            "msbart_latent": torch.from_numpy(self.msbart_latents[idx]),
            "meta_feats": torch.from_numpy(self.meta_feats[idx]),
            "mol_feat": torch.from_numpy(self.mol_features[idx]),
            "neutral_mass": float(self.neutral_masses[idx]),
            "canonical_smiles": self.canonical_smiles[idx],
        }


class RetrievalLightningModel(L.LightningModule):
    """Contrastive dual-encoder scorer mapping (MS-BART latent + meta) <-> molecule features."""

    def __init__(
        self,
        msbart_latent_dim: int,
        meta_dim: int,
        mol_feat_dim: int,
        proj_dim: int = 256,
        lr: float = 1e-4,
        candidate_pool=None,
        val_rows: list[dict] | None = None,
        ppm_tol: float = 15.0,
    ):
        super().__init__()
        self.save_hyperparameters(
            ignore=["candidate_pool", "val_rows"]
        )
        self.lr = lr
        self.candidate_pool = candidate_pool
        self.val_rows = val_rows or []
        self.ppm_tol = ppm_tol

        self.spec_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(msbart_latent_dim + meta_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(mol_feat_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.659))  # exp(2.659) ~= 14.3

    def encode_spectrum(self, msbart_latent: torch.Tensor, meta_feats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([msbart_latent, meta_feats], dim=-1)
        return F.normalize(self.spec_proj(x), dim=-1)

    def encode_molecule(self, mol_feats: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_proj(mol_feats), dim=-1)

    def forward(self, msbart_latent: torch.Tensor, meta_feats: torch.Tensor, mol_feats: torch.Tensor):
        z_spec = self.encode_spectrum(msbart_latent, meta_feats)
        z_mol = self.encode_molecule(mol_feats)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (z_spec @ z_mol.T)

    def _contrastive_loss(self, batch: dict) -> torch.Tensor:
        logits = self(batch["msbart_latent"], batch["meta_feats"], batch["mol_feat"])
        targets = torch.arange(logits.size(0), device=logits.device)
        loss_s2m = F.cross_entropy(logits, targets)
        loss_m2s = F.cross_entropy(logits.T, targets)
        return 0.5 * (loss_s2m + loss_m2s)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._contrastive_loss(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._contrastive_loss(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        if not self.val_rows or self.candidate_pool is None:
            return

        self.eval()
        reciprocal_ranks = []
        with torch.no_grad():
            pool_mol_t = torch.as_tensor(
                self.candidate_pool.mol_features, dtype=torch.float32, device=self.device
            )
            # Encode all pool candidates into the shared 256-d normalized space once per epoch
            pool_embeds_np = self.encode_molecule(pool_mol_t).cpu().numpy()
            projected_pool = CandidatePool(
                canonical_smiles=self.candidate_pool.canonical_smiles,
                exact_masses=self.candidate_pool.exact_masses,
                mol_features=pool_embeds_np,
            )

            for row in self.val_rows:
                latent_t = torch.as_tensor(
                    row["msbart_latent"], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                meta_t = torch.as_tensor(
                    row["meta_feats"], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                spec_vec = self.encode_spectrum(latent_t, meta_t).squeeze(0).cpu().numpy()

                preds = rank_candidates_for_spectrum(
                    pool=projected_pool,
                    spec_query_vec=spec_vec,
                    target_neutral_mass=float(row["neutral_mass"]),
                    top_k=25,
                    ppm_tol=self.ppm_tol,
                )
                target_smi = row["canonical_smiles"]
                rr = 0.0
                for rank_idx, pred_smi in enumerate(preds, start=1):
                    if pred_smi == target_smi:
                        rr = 1.0 / rank_idx
                        break
                reciprocal_ranks.append(rr)

        mrr_25 = float(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1))
        self.log("val_mrr_at_25", mrr_25, prog_bar=True, sync_dist=False)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)