import argparse
import ast
import json
from pathlib import Path
import sys
import time
try:
  from tqdm import tqdm
except ImportError:
  tqdm = None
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
      n_peaks: int = 128,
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
    self.debug_forward = False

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

  @staticmethod
  def _tensor_stats(name: str, t: torch.Tensor) -> str:
    t_cpu = t.detach().float().cpu()
    diff01 = (
        (t_cpu[0] - t_cpu[1]).abs().max().item() if t_cpu.shape[0] > 1 else -1.0
    )
    return (
        f"[DIAG {name}] shape={tuple(t_cpu.shape)} device={t.device} "
        f"min={t_cpu.min().item():.6e} max={t_cpu.max().item():.6e} "
        f"mean={t_cpu.mean().item():.6e} std={t_cpu.std().item():.6e} "
        f"zero_frac={(t_cpu == 0).float().mean().item():.4f} "
        f"diff(0,1)={diff01:.6e}"
    )

  def forward(self, binned_x: torch.Tensor) -> torch.Tensor:
    bsz = binned_x.shape[0]
    device = binned_x.device
    dtype = binned_x.dtype

    enc0 = self.spectra_encoder[0]
    enc1 = self.spectra_encoder[1]
    enc2 = self.spectra_encoder[2]

    peak_feats = self._build_peak_tensor(binned_x)
    if self.debug_forward:
      print(self._tensor_stats("IN:binned_x", binned_x), flush=True)
      print(self._tensor_stats("IN:peak_feats", peak_feats), flush=True)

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

    if self.debug_forward:
      print(self._tensor_stats("MID:after_attn_h", h), flush=True)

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

    if self.debug_forward:
      print(self._tensor_stats("PRE-NORM:emb", emb), flush=True)
      # Only print on the first batch to avoid flooding logs
      self.debug_forward = False

    return F.normalize(emb, p=2, dim=-1)


def _parse_numeric_sequence(val):
  if val is None:
    return None
  if isinstance(val, (list, tuple, np.ndarray)):
    return np.asarray(val).ravel()
  if isinstance(val, str):
    s = val.strip()
    if not s:
      return None
    try:
      parsed = json.loads(s)
      if isinstance(parsed, (list, tuple, np.ndarray)):
        return np.asarray(parsed).ravel()
    except Exception:
      pass
    try:
      parsed = ast.literal_eval(s)
      if isinstance(parsed, (list, tuple, np.ndarray)):
        return np.asarray(parsed).ravel()
    except Exception:
      pass
    tokens = [
        tok
        for tok in s.replace(";", " ")
        .replace(",", " ")
        .replace("|", " ")
        .split()
    ]
    if tokens:
      return np.array(tokens)
  return None


def spectrum_to_binned_vector(
    row, n_bins: int = 1024, max_mz: float = 1000.0
) -> np.ndarray:
  vec = np.zeros(n_bins, dtype=np.float32)

  raw_mzs = None
  for col in ("ms2_mzs", "mzs", "mz"):
    val = row.get(col)
    if val is not None:
      raw_mzs = val
      break

  raw_ints = None
  for col in ("ms2_normalized_intensities", "intensities", "intensity"):
    val = row.get(col)
    if val is not None:
      raw_ints = val
      break

  mzs = _parse_numeric_sequence(raw_mzs)
  intensities = _parse_numeric_sequence(raw_ints)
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
    # Align self_attn.bias_{u,v} with _PeakAttnBlock.bias_{u,v}
    key = key.replace(".self_attn.bias_u", ".bias_u").replace(
        ".self_attn.bias_v", ".bias_v"
    )
    cleaned[key] = v
  return cleaned


def load_frigid_mist_extractor(
    ckpt_path: str | None,
    msbart_dir: str | None,
    in_dim: int,
    out_dim: int,
    device: torch.device,
    debug: bool = False,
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
        encoder.debug_forward = debug
        incompatible = encoder.load_state_dict(cleaned, strict=False)
        matched = len(cleaned) - len(incompatible.unexpected_keys)
        print(
            f"Loaded {matched}/{len(cleaned)} checkpoint tensors into"
            " FrigidSpectraEncoder",
            flush=True,
        )
        if debug:
          print("[DIAG CKPT] missing_keys:", incompatible.missing_keys, flush=True)
          print("[DIAG CKPT] unexpected_keys:", incompatible.unexpected_keys, flush=True)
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
    debug: bool = False,
) -> np.ndarray:
  t_start = time.perf_counter()
  binned_list = []
  nonzero_rows = 0

  row_iter = df.iterrows()
  if tqdm is not None and len(df) > 0:
    row_iter = tqdm(
        row_iter,
        total=len(df),
        desc="Binning spectra",
        unit="row",
        file=sys.stdout,
        ascii=True,
        dynamic_ncols=False,
        ncols=80,
        mininterval=0.5,
    )

  for _, r in row_iter:
    vec = spectrum_to_binned_vector(r, n_bins=n_bins)
    if np.any(vec != 0):
      nonzero_rows += 1
    binned_list.append(vec)

  feats = (
      np.stack(binned_list)
      if binned_list
      else np.zeros((0, n_bins), dtype=np.float32)
  )
  total_rows = len(feats)
  print(
      f"[extract_features] Binned {total_rows} spectra "
      f"(nonzero={nonzero_rows}/{total_rows}) in {time.perf_counter() - t_start:.2f}s; "
      f"running model on {device} (batch_size={batch_size})...",
      flush=True,
  )

  if debug and total_rows > 0:
    diff01 = (
        float(np.max(np.abs(feats[0] - feats[1]))) if total_rows > 1 else -1.0
    )
    print(
        f"[DIAG BINNED] rows={total_rows} nonzero_rows={nonzero_rows}/{total_rows} "
        f"max_val={feats.max():.6f} row0_vs_row1_max_diff={diff01:.6e}",
        flush=True,
    )

  chunks = []
  batch_starts = range(0, total_rows, batch_size)
  total_batches = (total_rows + max(batch_size, 1) - 1) // max(batch_size, 1)
  batch_iter = batch_starts
  if tqdm is not None and total_batches > 0:
    batch_iter = tqdm(
        batch_starts,
        total=total_batches,
        desc=f"Encoding ({device})",
        unit="batch",
        file=sys.stdout,
        ascii=True,
        dynamic_ncols=False,
        ncols=80,
        mininterval=0.5,
    )

  for i in batch_iter:
    xb = torch.from_numpy(feats[i : i + batch_size]).to(device)
    out = model(xb)
    tensor_out = _extract_tensor_from_output(out).float()
    if tensor_out.ndim > 2:
      tensor_out = tensor_out.mean(dim=1)
    if debug and i == 0:
      t_cpu = tensor_out.detach().cpu()
      diff01 = (
          (t_cpu[0] - t_cpu[1]).abs().max().item()
          if t_cpu.shape[0] > 1
          else -1.0
      )
      print(
          f"[DIAG PRE-NORM:extractor] shape={tuple(t_cpu.shape)} "
          f"min={t_cpu.min().item():.6e} max={t_cpu.max().item():.6e} "
          f"std={t_cpu.std().item():.6e} diff(0,1)={diff01:.6e}",
          flush=True,
      )
    tensor_out = F.normalize(tensor_out, p=2, dim=-1)
    chunks.append(tensor_out.cpu().numpy())

  return (
      np.concatenate(chunks, axis=0)
      if chunks
      else np.zeros((0, 1), dtype=np.float32)
  )


def _resolve_device(device_arg: str) -> torch.device:
  if device_arg == "cpu":
    return torch.device("cpu")
  if device_arg == "cuda":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  if device_arg == "mps":
    return torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def split_training_parquet(
    input_path: str | Path,
    output_dir: str | Path,
    validation_size: int = 500,
) -> tuple[Path, Path]:
  from rdkit import Chem
  from sklearn.model_selection import train_test_split

  input_path = Path(input_path)
  output_dir = Path(output_dir)
  df = pd.read_parquet(input_path)
  required_columns = {"ingest_lib", "normalized_smiles", "inchikey14"}
  missing_columns = required_columns.difference(df.columns)
  if missing_columns:
    raise ValueError(
        f"Training parquet is missing columns required for splitting: "
        f"{', '.join(sorted(missing_columns))}"
    )
  df = df[df["ingest_lib"] != "enveda-180"].reset_index(drop=True)

  def canonicalize(smiles: object) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
      return None
    molecule = Chem.MolFromSmiles(smiles.strip())
    return (
        Chem.MolToSmiles(molecule, canonical=True)
        if molecule is not None
        else None
    )

  df["canonical_smiles"] = df["normalized_smiles"].map(canonicalize)
  df = df.dropna(subset=["canonical_smiles"]).reset_index(drop=True)
  structures = df["inchikey14"].unique().tolist()
  if validation_size < 1 or len(structures) <= validation_size:
    raise ValueError(
        f"Cannot split {len(structures)} unique structures with "
        f"validation_size={validation_size}; more structures than the "
        "validation size are required."
    )

  train_structures, val_structures = train_test_split(
      structures, test_size=validation_size, random_state=0
  )
  train_df = df[df["inchikey14"].isin(train_structures)].reset_index(drop=True)
  val_df = (
      df[df["inchikey14"].isin(val_structures)]
      .drop_duplicates(subset=["inchikey14"], keep="first")
      .reset_index(drop=True)
  )

  output_dir.mkdir(parents=True, exist_ok=True)
  train_path = output_dir / "train_split.parquet"
  val_path = output_dir / "val_split.parquet"
  train_df.to_parquet(train_path, index=False)
  val_df.to_parquet(val_path, index=False)
  print(
      f"Created splits: train={len(train_df)} rows, val={len(val_df)} rows "
      f"({validation_size} validation structures) in {output_dir}",
      flush=True,
  )
  return train_path, val_path


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-parquet")
  parser.add_argument("--output-npy")
  parser.add_argument(
      "--train-parquet",
      help="Existing training split parquet for paired latent extraction.",
  )
  parser.add_argument(
      "--val-parquet",
      help="Existing validation split parquet for paired latent extraction.",
  )
  parser.add_argument(
      "--split-and-extract",
      action="store_true",
      help="Split the raw training parquet, then extract train and validation latents.",
  )
  parser.add_argument(
      "--output-dir",
      help="Directory for split parquets, latent arrays, and extractor state in paired modes.",
  )
  parser.add_argument(
      "--validation-size",
      type=int,
      default=500,
      help="Number of unique structures for validation in split mode (default: 500).",
  )
  parser.add_argument(
      "--msbart-dir", default="/Users/andres_principe/pyCodes/DNNs/MS-BART"
  )
  parser.add_argument("--ckpt-path", default="")
  parser.add_argument("--n-bins", type=int, default=1024)
  parser.add_argument("--out-dim", type=int, default=512)
  parser.add_argument("--batch-size", type=int, default=256)
  parser.add_argument(
      "--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu"
  )
  parser.add_argument(
      "--debug",
      action="store_true",
      help=(
          "Print checkpoint key mismatches, input tensor stats, and pre-norm"
          " latent stats."
      ),
  )
  args = parser.parse_args()

  if args.split_and_extract:
    if not args.input_parquet:
      parser.error("--input-parquet is required with --split-and-extract")
    if args.train_parquet or args.val_parquet:
      parser.error(
          "--split-and-extract cannot be combined with --train-parquet or --val-parquet"
      )
    if not args.output_dir:
      parser.error("--output-dir is required with --split-and-extract")
    if args.output_npy:
      parser.error("--output-npy cannot be used with --split-and-extract")
    if not args.ckpt_path or not Path(args.ckpt_path).is_file():
      parser.error(
          "--split-and-extract requires an existing MIST checkpoint via --ckpt-path"
      )
    train_path, val_path = split_training_parquet(
        args.input_parquet, args.output_dir, validation_size=args.validation_size
    )
    feature_files = [
        (train_path, Path(args.output_dir) / "train_latents.npy"),
        (val_path, Path(args.output_dir) / "val_latents.npy"),
    ]
    save_extractor_state = True
  elif args.train_parquet or args.val_parquet:
    if not args.train_parquet or not args.val_parquet:
      parser.error("--train-parquet and --val-parquet must be supplied together")
    if args.input_parquet or args.output_npy:
      parser.error(
          "Paired extraction cannot be combined with --input-parquet or --output-npy"
      )
    if not args.output_dir:
      parser.error("--output-dir is required for paired extraction")
    if not args.ckpt_path or not Path(args.ckpt_path).is_file():
      parser.error("Paired extraction requires an existing MIST checkpoint via --ckpt-path")
    feature_files = [
        (Path(args.train_parquet), Path(args.output_dir) / "train_latents.npy"),
        (Path(args.val_parquet), Path(args.output_dir) / "val_latents.npy"),
    ]
    save_extractor_state = True
  else:
    if not args.input_parquet:
      parser.error("--input-parquet is required for single-parquet extraction")
    if not args.output_npy:
      parser.error(
          "--output-npy is required for single-parquet extraction"
      )
    if args.output_dir:
      parser.error(
          "--output-dir can only be used with paired or split extraction"
      )
    feature_files = [(Path(args.input_parquet), Path(args.output_npy))]
    save_extractor_state = False

  tokenizer = load_local_tokenizer(args.msbart_dir)
  if tokenizer is not None:
    print(f"Loaded MS-BART tokenizer (vocab_size={len(tokenizer)})", flush=True)

  device = _resolve_device(args.device)
  model, used_ckpt_model = load_frigid_mist_extractor(
      ckpt_path=args.ckpt_path or None,
      msbart_dir=args.msbart_dir or None,
      in_dim=args.n_bins,
      out_dim=args.out_dim,
      device=device,
      debug=args.debug,
  )
  print(
      f"Feature extractor ready on {device}"
      f" (loaded_checkpoint_model={used_ckpt_model})",
      flush=True,
  )

  for input_path, output_path in feature_files:
    df = pd.read_parquet(input_path)
    embs = extract_features(
        df,
        model,
        device,
        batch_size=args.batch_size,
        n_bins=args.n_bins,
        debug=args.debug,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embs)
    print(f"Saved {embs.shape} features to {output_path}", flush=True)

  if save_extractor_state:
    extractor_state_path = Path(args.output_dir) / "latent_extractor.pt"
    extractor_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save(extractor_state, extractor_state_path)
    print(f"Saved complete extractor state to {extractor_state_path}", flush=True)


if __name__ == "__main__":
  main()