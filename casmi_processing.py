import torch
import pandas as pd
import numpy as np
from tokenizers import Tokenizer, models, trainers
from tokenizers.processors import TemplateProcessing
import os
import lightning as L
from tqdm import tqdm

# process_spectra and tokenize_df_smiles use DataFrame.progress_apply, which only exists after this call.
tqdm.pandas()

def process_spectra(df: pd.DataFrame, max_len: int = 128) -> pd.DataFrame:
    """Transforming mass spectrum"""
    def _process_spectrum(row):
        # sort mzs, intensities
        sort_mask = np.argsort(row.ms2_normalized_intensities)[::-1]
        sorted_mzs = row.ms2_mzs[sort_mask]
        sorted_intensities = row.ms2_normalized_intensities[sort_mask]

        # truncate to max len~
        truncated_mzs = sorted_mzs[:max_len - 1]
        truncated_intensities = sorted_intensities[:max_len - 1]

        # normalize intensities
        normalized_intensities = truncated_intensities / truncated_intensities.max()

        return truncated_mzs, normalized_intensities

    mzs, ints = zip(*df.progress_apply(_process_spectrum, axis=1))
    df['processed_mzs'] = mzs
    df['processed_intensities'] = ints
    return df

def train_bpe_tokenizer(
    structures: list[str], 
    vocab_size: int = 512, 
    pad_id: int = 0, 
    bos_id: int = 1, 
    eos_id: int = 2
) -> Tokenizer:
    """Smiles BPE tokenizer"""
    os.environ["TOKENIZERS_PARALLELISM"] = "true"      

    full_alphabet = list(set(list("".join(structures))))
    tokenizer = Tokenizer(models.BPE())
    special_tokens = [
        ("<pad>", pad_id),
        ("<s>", bos_id),
        ("</s>", eos_id),
    ]
    tokenizer.post_processor = TemplateProcessing(
        single="<s> $A </s>", special_tokens=special_tokens
    )
    special_tokens = ["<pad>", "<s>", "</s>"]

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=full_alphabet,
        special_tokens=special_tokens,
        show_progress=True,
    )
    tokenizer.train_from_iterator(structures, trainer)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return tokenizer

def tokenize_df_smiles(df: pd.DataFrame, tokenizer: Tokenizer) -> pd.DataFrame:
    df['bpe_tokenized_smiles'] = df.normalized_smiles.progress_apply(
        lambda x: np.array(tokenizer.encode(x).ids, dtype=int)
    )
    return df

def decode_tokenized_smiles(
    bpe_smiles_tokens: list,
    tokenizer: Tokenizer) -> str:
    """Utility for decoding bpe smiles"""
    return tokenizer.decode(bpe_smiles_tokens).replace(' ', '')