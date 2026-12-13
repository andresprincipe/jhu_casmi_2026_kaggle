import tempfile
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import msbart


class MSBartSplitTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.input_path = self.root / "train.parquet"
    self.output_dir = self.root / "msbart_latents"

  def test_split_matches_notebook_structure_and_filtering_rules(self):
    rows = [
        {
            "ingest_lib": "other",
            "normalized_smiles": "C",
            "inchikey14": "A",
            "row": "a1",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "C",
            "inchikey14": "A",
            "row": "a2",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "CC",
            "inchikey14": "B",
            "row": "b",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "O",
            "inchikey14": "C",
            "row": "c",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "N",
            "inchikey14": "D",
            "row": "d",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "CO",
            "inchikey14": "E",
            "row": "e",
        },
        {
            "ingest_lib": "other",
            "normalized_smiles": "invalid",
            "inchikey14": "INVALID",
            "row": "invalid",
        },
        {
            "ingest_lib": "enveda-180",
            "normalized_smiles": "C",
            "inchikey14": "EXCLUDED",
            "row": "excluded",
        },
    ]
    pd.DataFrame(rows).to_parquet(self.input_path, index=False)

    train_path, val_path = msbart.split_training_parquet(
        self.input_path, self.output_dir, validation_size=2
    )
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    train_keys = set(train_df["inchikey14"])
    val_keys = set(val_df["inchikey14"])
    self.assertFalse(train_keys.intersection(val_keys))
    self.assertEqual(train_keys.union(val_keys), {"A", "B", "C", "D", "E"})
    self.assertEqual(len(val_df), 2)
    self.assertEqual(val_df["inchikey14"].nunique(), 2)
    self.assertTrue(train_df["canonical_smiles"].notna().all())
    self.assertTrue(val_df["canonical_smiles"].notna().all())

  def test_split_requires_more_unique_structures_than_validation_size(self):
    pd.DataFrame([
        {
            "ingest_lib": "other",
            "normalized_smiles": "C",
            "inchikey14": "A",
        }
    ]).to_parquet(self.input_path, index=False)

    with self.assertRaisesRegex(
        ValueError, "more structures than the validation size"
    ):
      msbart.split_training_parquet(
          self.input_path, self.output_dir, validation_size=1
      )

    self.assertFalse(self.output_dir.exists())

  def test_split_and_extract_cli_writes_both_latent_arrays(self):
    rows = [
        {
            "ingest_lib": "other",
            "normalized_smiles": "C",
            "inchikey14": f"KEY-{index}",
        }
        for index in range(5)
    ]
    pd.DataFrame(rows).to_parquet(self.input_path, index=False)
    checkpoint = self.root / "mist_msg.pt"
    checkpoint.touch()

    argv = [
        "msbart.py",
        "--split-and-extract",
        "--input-parquet",
        str(self.input_path),
        "--output-dir",
        str(self.output_dir),
        "--validation-size",
        "2",
        "--ckpt-path",
        str(checkpoint),
    ]
    with mock.patch.object(sys, "argv", argv), \
         mock.patch.object(msbart, "load_local_tokenizer", return_value=None), \
         mock.patch.object(
             msbart, "load_frigid_mist_extractor", return_value=(object(), True)
         ), \
         mock.patch.object(
             msbart,
             "extract_features",
             side_effect=lambda df, *args, **kwargs: np.zeros(
                 (len(df), 4), dtype=np.float32
             ),
         ) as extract:
      msbart.main()

    self.assertEqual(extract.call_count, 2)
    self.assertEqual(
        np.load(self.output_dir / "train_latents.npy").shape,
        (3, 4),
    )
    self.assertEqual(
        np.load(self.output_dir / "val_latents.npy").shape,
        (2, 4),
    )


if __name__ == "__main__":
  unittest.main()
