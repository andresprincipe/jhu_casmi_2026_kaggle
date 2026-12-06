import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from casmi_model_utils import MSBARTLatentExtractor


def load_msbart_bundle(msbart_dir: str, device: str):
    """Load tokenizer and pretrained MS-BART model from a local/Kaggle input path."""
    from transformers import AutoTokenizer, BartForConditionalGeneration

    tokenizer_path = os.path.join(msbart_dir, "ms-bart-tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    model = BartForConditionalGeneration.from_pretrained(msbart_dir, local_files_only=True)
    model.to(device)
    model.eval()
    return model, tokenizer


def format_spectrum_inputs(df: pd.DataFrame) -> list[str]:
    """Convert spectrum rows into input strings/prompts for MS-BART's tokenizer."""
    formatted = []
    for _, row in df.iterrows():
        mzs = np.asarray(row.get("ms2_mzs", []), dtype=np.float32)
        ints = np.asarray(row.get("ms2_normalized_intensities", []), dtype=np.float32)
        prec_mz = float(row.get("precursor_mz", 0.0) or 0.0)

        # Sort peaks by descending intensity and keep top peaks
        if len(mzs) > 0 and len(ints) == len(mzs):
            order = np.argsort(-ints)[:128]
            peaks_str = " ".join(f"{mzs[i]:.4f}:{ints[i]:.4f}" for i in order)
        else:
            peaks_str = ""
        formatted.append(f"precursor:{prec_mz:.4f} | {peaks_str}")
    return formatted


@torch.no_grad()
def extract_latents_for_df(
    df: pd.DataFrame,
    msbart_model,
    tokenizer,
    device: str,
    batch_size: int = 64,
    max_length: int = 512,
    num_layers_to_fuse: int = 3,
    use_amp: bool = True,
) -> np.ndarray:
    """Compute fused MS-BART encoder latent vectors of shape (len(df), D_latent)."""
    extractor = MSBARTLatentExtractor(
        msbart_model=msbart_model,
        num_layers_to_fuse=num_layers_to_fuse,
        freeze=True,
    ).to(device)
    extractor.eval()

    texts = format_spectrum_inputs(df)
    all_latents = []
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_amp and device == "cuda")):
            latent = extractor.encode_batch(input_ids=input_ids, attention_mask=attention_mask)

        all_latents.append(latent.float().cpu().numpy())

    return np.vstack(all_latents).astype(np.float32) if all_latents else np.zeros((0, 1), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Extract MS-BART latent features for CASMI spectra.")
    parser.add_argument("--input-parquet", required=True)
    parser.add_argument("--msbart-dir", required=True)
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(args.input_parquet)

    if args.num_shards > 1:
        df = df.iloc[args.shard_idx :: args.num_shards].reset_index(drop=True)

    model, tokenizer = load_msbart_bundle(args.msbart_dir, device=device)
    latents = extract_latents_for_df(
        df=df,
        msbart_model=model,
        tokenizer=tokenizer,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_layers_to_fuse=args.num_layers,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_npy)), exist_ok=True)
    np.save(args.output_npy, latents)
    print(f"Saved latents {latents.shape} to {args.output_npy}")


if __name__ == "__main__":
    main()