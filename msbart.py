import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class SpectralRetrievalEncoder(nn.Module):
  """Lightweight spectral-to-embedding encoder for retrieval pipelines."""

  def __init__(self, in_dim: int = 1024, embed_dim: int = 256):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Linear(512, embed_dim),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    emb = self.net(x)
    return nn.functional.normalize(emb, p=2, dim=-1)


def featurize_spectrum_row(row, n_bins: int = 1024, max_mz: float = 1000.0) -> np.ndarray:
  """Bin (m/z, intensity) pairs from a dataframe row into a fixed vector."""
  vec = np.zeros(n_bins, dtype=np.float32)
  mzs = row.get("mzs", None)
  intensities = row.get("intensities", None)

  if mzs is not None and intensities is not None:
    for mz, inten in zip(mzs, intensities):
      try:
        mz_val = float(mz)
        int_val = float(inten)
      except (TypeError, ValueError):
        continue
      if 0.0 <= mz_val < max_mz and int_val > 0.0:
        idx = min(int((mz_val / max_mz) * n_bins), n_bins - 1)
        vec[idx] += np.log1p(int_val)

  norm = np.linalg.norm(vec)
  if norm > 0:
    vec /= norm
  return vec


def load_retrieval_encoder(
    ckpt_path: str | None,
    device: str = "cpu",
    in_dim: int = 1024,
    embed_dim: int = 256,
) -> SpectralRetrievalEncoder:
  """Load optional checkpoint weights if present; otherwise initialize encoder."""
  encoder = SpectralRetrievalEncoder(in_dim=in_dim, embed_dim=embed_dim)
  if ckpt_path:
    p = Path(ckpt_path)
    if p.is_file():
      state = torch.load(p, map_location="cpu", weights_only=True)
      if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
      encoder.load_state_dict(state, strict=False)
  encoder.to(device)
  encoder.eval()
  return encoder


@torch.no_grad()
def extract_spectral_embeddings(
    df: pd.DataFrame,
    encoder: SpectralRetrievalEncoder,
    device: str = "cpu",
    batch_size: int = 128,
    n_bins: int = 1024,
) -> np.ndarray:
  feats = np.stack(
      [featurize_spectrum_row(row, n_bins=n_bins) for _, row in df.iterrows()],
      axis=0,
  )
  out = []
  for start in range(0, len(feats), batch_size):
    batch = torch.from_numpy(feats[start : start + batch_size]).to(device)
    out.append(encoder(batch).cpu().numpy())
  return np.concatenate(out, axis=0) if out else np.zeros((0, 256), dtype=np.float32)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-parquet", required=True)
  parser.add_argument("--output-npy", required=True)
  parser.add_argument("--ckpt-path", default="")
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--n-bins", type=int, default=1024)
  parser.add_argument("--embed-dim", type=int, default=256)
  args = parser.parse_args()

  device = "cuda" if torch.cuda.is_available() else "cpu"
  df = pd.read_parquet(args.input_parquet)
  encoder = load_retrieval_encoder(
      ckpt_path=args.ckpt_path or None,
      device=device,
      in_dim=args.n_bins,
      embed_dim=args.embed_dim,
  )
  embs = extract_spectral_embeddings(
      df=df,
      encoder=encoder,
      device=device,
      batch_size=args.batch_size,
      n_bins=args.n_bins,
  )
  out_path = Path(args.output_npy)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.save(out_path, embs)
  print(f"Saved spectral embeddings {embs.shape} to {out_path}")


if __name__ == "__main__":
  main()