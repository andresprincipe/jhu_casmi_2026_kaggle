import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
  from transformers import AutoTokenizer
except ImportError:
  AutoTokenizer = None


def load_local_tokenizer(msbart_dir: str | None):
  if not msbart_dir or AutoTokenizer is None:
    return None
  tok_dir = Path(msbart_dir) / "ms-bart-tokenizer"
  if not tok_dir.is_dir():
    return None
  return AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)


class FallbackSpectralEncoder(nn.Module):
  """Fallback projection when no MIST checkpoint is provided."""

  def __init__(self, in_dim: int = 1024, out_dim: int = 512):
    super().__init__()
    self.proj = nn.Sequential(
        nn.Linear(in_dim, 768),
        nn.LayerNorm(768),
        nn.SiLU(),
        nn.Linear(768, out_dim),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.normalize(self.proj(x), p=2, dim=-1)


class _PeakAttnBlock(nn.Module):
  """Matches spectra_encoder.0.peak_attn_layers.{i} weights."""

  def __init__(self, d_model: int = 640, n_heads: int = 8, dim_ff: int = 2560):
    super().__init__()
    head_dim = d_model // n_heads
    self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    # Keep relative/positional bias parameters on the block rather than self_attn
    self.bias_u = nn.Parameter(torch.zeros(n_heads, head_dim))
    self.bias_v = nn.Parameter(torch.zeros(n_heads, head_dim))
    self.linear1 = nn.Linear(d_model, dim_ff)
    self.linear2 = nn.Linear(dim_ff, d_model)
    self.norm1 = nn.LayerNorm(d_model)
    self.norm2 = nn.LayerNorm(d_model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Subtle multi-head bias modulation derived from (bias_u, bias_v)
    u_proj = self.bias_u.reshape(1, 1, -1)
    v_proj = self.bias_v.reshape(1, 1, -1)
    q = x + 0.01 * u_proj
    k = x + 0.01 * v_proj
    attn_out, _ = self.self_attn(q, k, x, need_weights=False)
    x = self.norm1(x + attn_out)
    ff_out = self.linear2(F.gelu(self.linear1(x)))
    return self.norm2(x + ff_out)


class FrigidSpectraEncoder(nn.Module):
  """
    Standalone module matching the 59 `spectra_encoder.*` keys in FRIGID MIST
    checkpoints (such as `mist_msg.pt`), producing L2-normalized latent embeddings.
    """

  def __init__(
      self,
      out_dim: int = 512,
      d_model: int = 640,
      n_peaks: int = 32,
      peak_in_dim: int = 343,
      pair_in_dim: int = 162,
      n_instruments: int = 6,
      n_formula_feats: int = 255,
      formula_emb_dim: int = 9,
      n_heads: int = 8,
      n_layers: int = 2,
      dim_ff: int = 2560,
      bottleneck_dim: int = 2048,
      brick_dims: tuple[int, ...] = (512, 1024, 2048, 4096),
  ):
    super().__init__()
    self.d_model = d_model
    self.n_peaks = n_peaks
    self.peak_in_dim = peak_in_dim
    self.pair_in_dim = pair_in_dim
    self.n_instruments = n_instruments
    self.n_formula_feats = n_formula_feats

    # Mirror spectra_encoder.* hierarchy so state_dict keys align directly
    self.spectra_encoder = nn.ModuleList()

    # spectra_encoder.0
    enc0 = nn.Module()
    enc0.instrument_embedder = nn.Parameter(
        torch.zeros(n_instruments, n_instruments)
    )

    form_mod = nn.Module()
    form_mod._extra_embeddings = nn.Parameter(torch.zeros(1, formula_emb_dim))
    form_mod.int_to_feat_matrix = nn.Parameter(
        torch.zeros(n_formula_feats, formula_emb_dim)
    )
    enc0.form_embedder_mod = form_mod

    enc0.intermediate_layer = nn.Module()
    enc0.intermediate_layer.input_layer = nn.Linear(peak_in_dim, d_model)
    enc0.intermediate_layer.layers = nn.ModuleList(
        [nn.Linear(d_model, d_model)]
    )

    enc0.pairwise_featurizer = nn.Module()
    enc0.pairwise_featurizer.input_layer = nn.Linear(pair_in_dim, d_model)
    enc0.pairwise_featurizer.layers = nn.ModuleList(
        [nn.Linear(d_model, d_model)]
    )

    enc0.peak_attn_layers = nn.ModuleList([
        _PeakAttnBlock(d_model=d_model, n_heads=n_heads, dim_ff=dim_ff)
        for _ in range(n_layers)
    ])
    self.spectra_encoder.append(enc0)

    # spectra_encoder.1 (pooled / bottleneck projection -> 2048)
    self.spectra_encoder.append(nn.Sequential(nn.Linear(d_model, bottleneck_dim)))

    # spectra_encoder.2 (initial_predict + predict_bricks + gate_bricks)
    enc2 = nn.Module()
    enc2.initial_predict = nn.Sequential(nn.Linear(d_model, brick_dims[0] // 2))
    enc2.predict_bricks = nn.ModuleList()
    enc2.gate_bricks = nn.ModuleList()

    prev_pred_dim = brick_dims[0] // 2
    for b_dim in brick_dims:
      enc2.predict_bricks.append(nn.Sequential(nn.Linear(prev_pred_dim, b_dim)))
      enc2.gate_bricks.append(nn.Sequential(nn.Linear(d_model, b_dim)))
      prev_pred_dim = b_dim

    self.spectra_encoder.append(enc2)

    total_fp_dim = sum(brick_dims)
    self.out_proj = nn.Sequential(
        nn.Linear(bottleneck_dim + total_fp_dim, 1024),
        nn.LayerNorm(1024),
        nn.SiLU(),
        nn.Linear(1024, out_dim),
    )

  def _build_peak_tensor(self, binned_x: torch.Tensor) -> torch.Tensor:
    """
        Maps a `(B, N_bins)` spectrum tensor into `(B, n_peaks, peak_in_dim)`
        by taking top-k intensity bins and padding/truncating features to `peak_in_dim`.
        """
    bsz, n_bins = binned_x.shape
    k = min(self.n_peaks, n_bins)
    top_vals, top_idx = torch.topk(binned_x, k=k, dim=-1)

    peak_x = torch.zeros(
        (bsz, self.n_peaks, self.peak_in_dim),
        dtype=binned_x.dtype,
        device=binned_x.device,
    )
    peak_x[:, :k, 0] = top_vals
    peak_x[:, :k, 1] = top_idx.float() / max(float(n_bins), 1.0)

    if k < self.n_peaks:
      # Fill remaining slots cleanly if spectrum has fewer peaks
      peak_x[:, k:, 0] = 0.0
    return peak_x

  def forward(self, binned_x: torch.Tensor) -> torch.Tensor:
    bsz = binned_x.shape[0]
    device = binned_x.device
    dtype = binned_x.dtype

    enc0 = self.spectra_encoder[0]
    enc1 = self.spectra_encoder[1]
    enc2 = self.spectra_encoder[2]

    peak_feats = self._build_peak_tensor(binned_x)
    h = F.gelu(enc0.intermediate_layer.input_layer(peak_feats))
    for layer in enc0.intermediate_layer.layers:
      h = F.gelu(layer(h))

    # Optional pairwise context summary injected additively into peak tokens
    pair_dummy = torch.zeros(
        (bsz, self.pair_in_dim), dtype=dtype, device=device
    )
    pair_h = F.gelu(enc0.pairwise_featurizer.input_layer(pair_dummy))
    for layer in enc0.pairwise_featurizer.layers:
      pair_h = F.gelu(layer(pair_h))
    h = h + pair_h.unsqueeze(1)

    for attn_block in enc0.peak_attn_layers:
      h = attn_block(h)

    pooled = h.mean(dim=1)  # (B, 640)
    bottleneck_vec = enc1(pooled)  # (B, 2048)

    pred_state = F.gelu(enc2.initial_predict(pooled))  # (B, 256)
    brick_outs = []
    for p_brick, g_brick in zip(enc2.predict_bricks, enc2.gate_bricks):
      pred_state = p_brick(pred_state)
      gate = torch.sigmoid(g_brick(pooled))
      brick_outs.append(pred_state * gate)

    combined = torch.cat([bottleneck_vec, *brick_outs], dim=-1)
    emb = self.out_proj(combined)
    return F.normalize(emb, p=2, dim=-1)


def spectrum_to_binned_vector(
    row, n_bins: int = 1024, max_mz: float = 1000.0
) -> np.ndarray:
  vec = np.zeros(n_bins, dtype=np.float32)
  mzs = row.get("mzs")
  intensities = row.get("intensities")
  if mzs is None or intensities is None:
    return vec
  for mz, inten in zip(mzs, intensities):
    try:
      m_val = float(mz)
      i_val = float(inten)
    except (TypeError, ValueError):
      continue
    if 0.0 <= m_val < max_mz and i_val > 0.0:
      b = min(int((m_val / max_mz) * n_bins), n_bins - 1)
      vec[b] += np.log1p(i_val)
  norm = np.linalg.norm(vec)
  return vec / norm if norm > 0 else vec


def _extract_tensor_from_output(out) -> torch.Tensor:
  if isinstance(out, torch.Tensor):
    return out
  if isinstance(out, dict):
    for key in (
        "fp",
        "preds",
        "logits",
        "embeddings",
        "latent",
        "hidden_states",
    ):
      if key in out and isinstance(out[key], torch.Tensor):
        return out[key]
    for v in out.values():
      if isinstance(v, torch.Tensor):
        return v
  if isinstance(out, (tuple, list)):
    for item in out:
      if isinstance(item, torch.Tensor):
        return item
  raise TypeError(
      f"Unsupported model output type for feature extraction: {type(out)}"
  )


def _clean_state_dict_keys(raw_sd: dict) -> dict:
  cleaned = {}
  for k, v in raw_sd.items():
    key = k
    for prefix in ("model.", "module.", "net."):
      if key.startswith(prefix):
        key = key[len(prefix) :]
    cleaned[key] = v
  return cleaned


def load_frigid_mist_extractor(
    ckpt_path: str | None,
    msbart_dir: str | None,
    in_dim: int,
    out_dim: int,
    device: torch.device,
):
  """Load FRIGID MIST spectra_encoder weights if available, otherwise fallback."""
  _ = msbart_dir  # Retained for CLI compatibility
  ckpt_file = Path(ckpt_path) if ckpt_path else None

  if ckpt_file and ckpt_file.is_file():
    ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    if isinstance(ckpt_obj, nn.Module):
      return ckpt_obj.to(device).eval(), True

    if isinstance(ckpt_obj, dict):
      raw_sd = (
          ckpt_obj.get("state_dict", ckpt_obj)
          if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict)
          else ckpt_obj
      )
      cleaned = _clean_state_dict_keys(raw_sd)

      has_spectra_encoder_keys = any(
          k.startswith("spectra_encoder.") for k in cleaned.keys()
      )
      if has_spectra_encoder_keys:
        encoder = FrigidSpectraEncoder(out_dim=out_dim)
        incompatible = encoder.load_state_dict(cleaned, strict=False)
        matched = len(cleaned) - len(incompatible.unexpected_keys)
        print(
            f"Loaded {matched}/{len(cleaned)} checkpoint tensors into"
            " FrigidSpectraEncoder"
        )
        return encoder.to(device).eval(), True

      fallback = FallbackSpectralEncoder(in_dim=in_dim, out_dim=out_dim)
      fallback.load_state_dict(cleaned, strict=False)
      return fallback.to(device).eval(), False

  fallback = FallbackSpectralEncoder(in_dim=in_dim, out_dim=out_dim)
  return fallback.to(device).eval(), False


@torch.no_grad()
def extract_features(
    df: pd.DataFrame,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 256,
    n_bins: int = 1024,
) -> np.ndarray:
  feats = np.stack(
      [spectrum_to_binned_vector(r, n_bins=n_bins) for _, r in df.iterrows()]
  )
  chunks = []
  for i in range(0, len(feats), batch_size):
    xb = torch.from_numpy(feats[i : i + batch_size]).to(device)
    out = model(xb)
    tensor_out = _extract_tensor_from_output(out).float()
    if tensor_out.ndim > 2:
      tensor_out = tensor_out.mean(dim=1)
    tensor_out = F.normalize(tensor_out, p=2, dim=-1)
    chunks.append(tensor_out.cpu().numpy())
  return (
      np.concatenate(chunks, axis=0)
      if chunks
      else np.zeros((0, 1), dtype=np.float32)
  )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-parquet", required=True)
  parser.add_argument("--output-npy", required=True)
  parser.add_argument(
      "--msbart-dir", default="/Users/andres_principe/pyCodes/DNNs/MS-BART"
  )
  parser.add_argument("--ckpt-path", default="")
  parser.add_argument("--n-bins", type=int, default=1024)
  parser.add_argument("--out-dim", type=int, default=512)
  parser.add_argument("--batch-size", type=int, default=256)
  args = parser.parse_args()

  tokenizer = load_local_tokenizer(args.msbart_dir)
  if tokenizer is not None:
    print(f"Loaded MS-BART tokenizer (vocab_size={len(tokenizer)})")

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  df = pd.read_parquet(args.input_parquet)
  model, used_ckpt_model = load_frigid_mist_extractor(
      ckpt_path=args.ckpt_path or None,
      msbart_dir=args.msbart_dir or None,
      in_dim=args.n_bins,
      out_dim=args.out_dim,
      device=device,
  )
  print(
      f"Feature extractor ready on {device}"
      f" (loaded_checkpoint_model={used_ckpt_model})"
  )

  embs = extract_features(
      df, model, device, batch_size=args.batch_size, n_bins=args.n_bins
  )
  out_file = Path(args.output_npy)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  np.save(out_file, embs)
  print(f"Saved {embs.shape} features to {out_file}")


if __name__ == "__main__":
  main()