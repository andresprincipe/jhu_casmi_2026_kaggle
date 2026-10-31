# orchestrate modules into a single Pytorch Lightning Model
import lightning as L
from torch.optim import AdamW
from tokenizers import Tokenizer, models, trainers
from casmi_processing import decode_tokenized_smiles
from casmi_model_utils import PeakEmbedder
from casmi_model_utils import SpectrumEncoder
from casmi_model_utils import SmilesDecoder
# chemistry imports for molecule tokenization and evaluation
from rdkit.Chem import MolFromSmiles, MolToSmiles, MolToInchiKey
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

import numpy as np

FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)

def tanimoto_smiles(smiles1, smiles2):
    """ 
    we'll use Morgan radius 2 fps to define "tanimoto similarity" 
    in this notebook note: radius 2, counts=True, sparse 
    (no hashing).
    """
    mol1, mol2 = MolFromSmiles(smiles1), MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return None
    fp1, fp2 = FP_GEN.GetSparseFingerprint(mol1), FP_GEN.GetSparseFingerprint(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

class DeNovoLightningModel(L.LightningModule):
    
    def __init__(self, kwargs):
        super().__init__()
        self.peak_embedder = PeakEmbedder(**kwargs['peak_embedder'])
        self.spectrum_encoder = SpectrumEncoder(**kwargs['spectrum_encoder'])
        self.tokenizer = kwargs['tokenizer']
        self.smiles_decoder = SmilesDecoder(**kwargs['smiles_decoder'])
        self.optimizer_config = kwargs['optimizer']

    @classmethod
    def load_from_ckpt(cls, ckpt_path, cfg, **kwargs):
        cp = torch.load(
            load_config.ckpt_path,
            map_location=torch.device("cpu"),
            weights_only=False,
        )
        obj = cls(cp["hyper_parameters"])
        obj.load_state_dict(cp["state_dict"], strict=False)
        return obj

    def forward(self, batch, stage, return_encoder_states=False):
        encoded_spectra = self.spectrum_encoder(
            self.peak_embedder(batch['mzs'], batch['intensities']),
            batch['attention_mask']
        )
        outputs = {}
        if stage in ('fit', 'validate'):
            outputs = self.smiles_decoder(
                batch['structure_tokens'],
                encoded_spectra,
                batch['attention_mask'],
                structure_tokens=batch['structure_tokens']
            )
        if stage in ('validate', 'predict'):
            tokens, scores = self.smiles_decoder.generate(
                encoded_spectra,
                batch['attention_mask'],
                n_samples=self.smiles_decoder.n_samples_per_stage[stage],
                temperature=1., # experiment with this
            )
            outputs['generated_tokens'] = tokens
            outputs['generated_scores'] = scores
        if return_encoder_states:
            outputs['encoder_states'] = encoded_spectra
        return outputs

    def training_step(self, batch):
        outputs = self(batch, "fit")
        loss = outputs['loss']
        self.log(
            "train_loss",
            loss,
            sync_dist=False, # set True for multi-GPU training
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            logger=True,
            batch_size=batch['mzs'].shape[0],
        )
        return loss

    def validation_step(self, batch):
        forward_outputs = self(batch, "validate", return_encoder_states=True)
        loss = forward_outputs['loss']
        generated_tokens, generated_scores = self.smiles_decoder.generate(
            forward_outputs['encoder_states'],
            batch['attention_mask'],
            n_samples=10,
            temperature=1.0,
        )
        generation_metrics = self.compute_val_metrics(
            generated_tokens,
            generated_scores,
            batch['smiles']
        )

        metrics_dict = {
            "val_loss": loss,
            **{f"val_{k}": v for k, v in generation_metrics.items()},
        }
        self.log_dict(
            metrics_dict,
            add_dataloader_idx=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=(batch['mzs'].shape[0]),
        )

    def predict_step(self, batch):
        # forward() already generates for stage='predict'; generating a second time here just did
        # the same expensive sampling twice.
        outputs = self(batch, "predict")
        return batch['molecule_id'], outputs['generated_tokens'], outputs['generated_scores']

    def compute_val_metrics(self, generated_tokens, generated_scores, labels):
        decoded_smiles = [
            [decode_tokenized_smiles(tokens.tolist(),self.tokenizer) for tokens in token_seqs]
            for token_seqs in generated_tokens
        ]
        score_masks = [scores.argsort(descending=True) for scores in generated_scores]
        sorted_valid_smiles = [
            [smiles_seq[idx] for idx in mask if smiles_seq[idx] != '' and MolFromSmiles(smiles_seq[idx]) is not None]
            for smiles_seq, mask in zip(decoded_smiles, score_masks)
        ]
        top_valid_smiles = [
            smiles_seq[0]
            if len(smiles_seq) > 0 else None
            for smiles_seq in sorted_valid_smiles
        ]

        def _sm_to_ikey(smiles):
            return MolToInchiKey(MolFromSmiles(smiles)).split('-')[0]
        ikey_match = [
            _sm_to_ikey(smiles) == _sm_to_ikey(label)
            if smiles is not None else False
            for smiles, label in zip(top_valid_smiles, labels)
        ]
        tanimotos = [
            tanimoto_smiles(smiles, label)
            if smiles is not None else 0.0
            for smiles, label in zip(top_valid_smiles, labels)
        ]

        frac_ikey_match = np.mean(ikey_match)
        frac_valid_smiles = np.mean([x is not None for x in top_valid_smiles])
        mean_tanimoto = np.mean(tanimotos)

        return {
            'valid_smiles': frac_valid_smiles,
            'tanimoto': mean_tanimoto,
            'exact match': frac_ikey_match,
        }

    def configure_optimizers(self):
        return AdamW(
            self.parameters(),
            lr=self.optimizer_config['lr'],
        )