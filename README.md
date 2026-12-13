# CASMI 2026 Kaggle Project

## Files

| File | Description |
| --- | --- |
| `.gitignore` | Excludes credentials, downloaded data, environments, and generated files. |
| `README.md` | Project setup and training instructions. |
| `casmi_eval_2026.py` | Compares retrieval checkpoints on a shared validation pool. |
| `casmi_model_utils.py` | Dataset, data module, and neural-network component definitions. |
| `casmi_processing.py` | Processes spectra and tokenizes molecular SMILES. |
| `casmi-retrieval-submit-2026.ipynb` | Retrieval prediction and submission notebook, intended to run on Kaggle. |
| `casmi_train_2026.ipynb` | Notebook workflow for training the model. |
| `casmi_train_2026.py` | Command-line retrieval training script; reads local inputs and saves checkpoints. |
| `denovo.py` | PyTorch Lightning de novo model and training logic. |
| `kaggle_pull.py` | Downloads or stages Kaggle data sources for retrieval training. |
| `kaggle_push.py` | Pushes retrieval code, latents, and checkpoints to Kaggle datasets. |
| `original-casmi-denovo-tutorial.ipynb` | Original CASMI de novo tutorial notebook. |
| `requirements.txt` | Python dependencies for the project. |
| `setup_git.sh` | Configures Git and persistent SSH for a Run:ai container. |

## Setup

From the repository root, pip install requirements:

```bash
python -m pip install -r requirements.txt
```

The retrieval notebook expects the MS-BART checkout beside this repository.
From the project root, clone it there:

```bash
git clone https://github.com/OpenDFM/MS-BART.git ../MS-BART
```

Accept the CASMI competition rules on Kaggle. Before training, configure
credentials in `~/.kaggle/kaggle.json` or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
Keep credentials private.

For the CLI workflow below, you can instead place your Kaggle API credentials
in `kaggle.json` at the repository root (beside `kaggle_pull.py`) before
running `kaggle_pull.py`. The script copies it to `~/.kaggle/kaggle.json` and
restricts its file permissions. Do not commit or share this credentials file;
it is ignored by `.gitignore`.

### Pulling data with `kaggle_pull.py`

Run `kaggle_pull.py` before retrieval training to prepare its Kaggle inputs in
`<working-dir>` (default: `kaggle/working`). For each source, it first reuses
complete files already in the working directory, then checks the corresponding
`/kaggle/input/<dataset-slug>/` mount, and downloads with KaggleHub if no mount
is present.

| Kaggle source | Files prepared in `<working-dir>` | Used for |
| --- | --- | --- |
| CASMI competition `enveda-CASMI26-molecule-id-mass-spectra` | `train.parquet` | Rebuilding the training/validation split or generating latents |
| COCONUT `prvsiyan/coconut-casmi26-candidates` | `coconut-casmi26-candidates/coco_meta.pkl`, `coconut-casmi26-candidates/coco_mass.npy` | Candidate pool for retrieval training |
| `<owner>/casmi26-retrieval-latents` | `msbart_latents/train_split.parquet`, `val_split.parquet`, `train_latents.npy`, `val_latents.npy` | Precomputed training inputs; optional if generating latents locally |
| `<owner>/casmi26-retrieval-checkpoint` | `retrieval_checkpoint_upload/mist_msg.pt` | MIST weights, needed only to regenerate latents |

Set `--owner` to the Kaggle username that owns the two retrieval datasets, or
use `--latents-handle` and `--checkpoint-handle` to specify their full handles.
Kaggle credentials are read from `~/.kaggle/kaggle.json` or the supported
environment variables when a download is needed. Sources already mounted on
Kaggle do not require a download or credentials.

```bash
python kaggle_pull.py
python kaggle_pull.py --working-dir ./kaggle/working --owner YOUR_KAGGLE_USERNAME
python kaggle_pull.py --skip-mist-checkpoint  # if only using the existing latents
python kaggle_pull.py --skip-latents         # generate latents locally instead
python kaggle_pull.py --force                 # refresh required files from Kaggle
```

Use `--skip-latents` when regenerating latents from the raw competition parquet;
it still downloads the MIST checkpoint and prints the `msbart.py` command to run.
Do not combine it with `--skip-mist-checkpoint`.

When using published latents, their dataset must contain all four split and
array files. Missing or empty required files cause an error rather than
proceeding with incomplete training data. After preparing the sources, the
script prints a ready-to-run `casmi_train_2026.py` command. With
`--skip-latents`, it prints the `msbart.py` command to generate those files
locally instead. The pull script does not copy `latent_extractor.pt`; obtain
the matching extractor separately if it is needed for submission or pushing.

## Example training workflow

After Setup has prepared the Kaggle inputs, either use the published latents or
regenerate them before training.

### 1. Split data and generate latents with `msbart.py` (optional)

If you have not created train/validation splits in the notebook, `msbart.py`
can split the raw competition training parquet and generate both latent arrays
in one run. This follows the notebook split rules: it excludes `enveda-180`,
discards invalid SMILES, and reserves 500 unique structures for validation
(random seed `0`); pass `--validation-size N` to change the validation count.
The MIST checkpoint must be present for this mode; `kaggle_pull.py` downloads
it unless `--skip-mist-checkpoint` is used.

```bash
python msbart.py --split-and-extract \
  --input-parquet kaggle/working/train.parquet \
  --output-dir kaggle/working/msbart_latents \
  --msbart-dir ../MS-BART \
  --ckpt-path kaggle/working/retrieval_checkpoint_upload/mist_msg.pt \
  --device auto
```

The command writes `train_split.parquet`, `val_split.parquet`,
`train_latents.npy`, and `val_latents.npy` under `kaggle/working/msbart_latents/`,
and saves the complete `latent_extractor.pt` state used to create both arrays.
Existing files with those names are replaced.
If you already have split parquets, pass both `--train-parquet PATH` and
`--val-parquet PATH` with `--output-dir` to extract both arrays and save one
shared extractor state. Do not run separate single-parquet commands for train
and validation: each process initializes its own output projection.

### 2. Train the retrieval model

Run the training command after latent generation, or use the published latents
as downloaded during Setup:

```bash
python casmi_train_2026.py \
  --working-dir kaggle/working \
  --train-parquet kaggle/working/msbart_latents/train_split.parquet \
  --val-parquet kaggle/working/msbart_latents/val_split.parquet \
  --train-latents-path kaggle/working/msbart_latents/train_latents.npy \
  --val-latents-path kaggle/working/msbart_latents/val_latents.npy \
  --coconut-dir kaggle/working/coconut-casmi26-candidates
```

If you use the published latents, you can skip the `msbart.py` commands only
when their matching `latent_extractor.pt` is available. The MS-BART checkout
and MIST checkpoint are only needed to regenerate latents. The
`casmi_retrieval_train.ipynb` workflow also generates the train/validation
latents in one `msbart.py` process and saves the matching extractor state.

## Persistent training with `nohup`

To keep training after closing your terminal or disconnecting SSH, run this on
an always-on remote machine or cloud VM, from the project directory with `.venv`
activated:

```bash
nohup python -u casmi_train_2026.py --max-epochs 3 \
  --run-name msbart_retrieval_with_latents \
  --train-parquet kaggle/working/msbart_latents/train_split.parquet \
  --val-parquet kaggle/working/msbart_latents/val_split.parquet \
  --train-latents-path kaggle/working/msbart_latents/train_latents.npy \
  --val-latents-path kaggle/working/msbart_latents/val_latents.npy > train.log 2>&1 < /dev/null &
echo $! > train.pid
```

Check progress with `tail -f train.log`; stop the job with
`kill "$(cat train.pid)"`.

`nohup` prevents the job from stopping when its terminal closes; it does not
keep a computer awake. If training runs on your own computer, sleep pauses the
job, and shutdown stops it. To train while your computer sleeps, run the job on
a remote machine that stays awake.

## Training arguments

| Option | Default | Description |
| --- | --- | --- |
| `--max-epochs N` | `3` | Number of training epochs |
| `--run-name NAME` | `msbart_retrieval_alt` | Name used for checkpoint and log folders |
| `--working-dir PATH` | `./kaggle/working` | Where data, checkpoints, and logs are written |
| `--train-parquet PATH`, `--val-parquet PATH` | unset | Matching local training and validation splits; provide both or neither |
| `--train-latents-path PATH`, `--val-latents-path PATH` | required | Latent arrays aligned with the selected splits |
| `--coconut-dir PATH` | `<working-dir>/coconut-casmi26-candidates` if present | Local COCONUT candidate data |

Training does not download data. Run `kaggle_pull.py` first. If split paths are
omitted, training splits the locally prepared `<working-dir>/train.parquet`;
the supplied latent arrays must correspond to those splits. If COCONUT is not
present and `--coconut-dir` is omitted, training uses only training SMILES.

## Evaluating retrieval checkpoints

```bash
python casmi_eval_2026.py --working-dir kaggle/working
python casmi_eval_2026.py --working-dir kaggle/working \
  --coconut-dir kaggle/working/coconut-casmi26-candidates \
  --with-latents-checkpoint kaggle/working/retrieval_checkpoints/msbart_retrieval_with_latents/last.ckpt
```

The script uses the train/validation splits and validation latents in
`<working-dir>/msbart_latents/` and evaluates both named retrieval runs on a
shared pool. Without `--coconut-dir`, distractors come from training SMILES.
For each run, it picks the most recently modified non-`last` checkpoint, or
the most recent checkpoint if no other exists. Use `--no-latents-checkpoint`
or `--with-latents-checkpoint` to select a specific checkpoint instead.
Missing runs are reported and skipped; at least one checkpoint is required.

## Pushing retrieval assets to Kaggle

`kaggle_push.py` uploads the retrieval code, latent features, complete latent
extractor, and checkpoints to Kaggle datasets. It only needs `kagglehub` and
Kaggle credentials.

```bash
python kaggle_push.py                    # push retrieval assets
python kaggle_push.py --code-only        # only retrieval code modules
python kaggle_push.py --checkpoint-only  # only the MIST checkpoint
python kaggle_push.py --extractor-only   # only the complete latent extractor
python kaggle_push.py --latents-only     # only generated latent files
python kaggle_push.py --run-name NAME    # a specific retrieval run
python kaggle_push.py --dry-run          # stage the files, upload nothing
```

| Dataset | Contents |
| --- | --- |
| `<username>/casmi26-retrieval-code` | `msbart.py`, `retrieval.py`, `casmi_model_utils.py`, `casmi_train_2026.py`, `casmi_eval_2026.py` |
| `<username>/casmi26-retrieval-checkpoint` | `mist_msg.pt`, or the file supplied by `--ckpt-file PATH` |
| `<username>/casmi26-retrieval-extractor` | `latent_extractor.pt`, the complete state used for train, validation, and test latent extraction |
| `<username>/casmi26-retrieval-latents` | Contents of `<working-dir>/msbart_latents/`, including `latent_extractor.pt`, preserving subdirectories |
| `<username>/casmi26-retrieval-model` | Contents of the latest run under `<working-dir>/retrieval_checkpoints/`, if one exists |

Before a full push, the script requires non-empty `train_split.parquet`,
`val_split.parquet`, `train_latents.npy`, `val_latents.npy`, and
`latent_extractor.pt` generated in the same `msbart.py` invocation as both
split latent arrays (using `--split-and-extract` or paired split-parquet mode).
The extractor must be saved from the same model instance that generated both
latent arrays. The latent directory is uploaded directly, rather than duplicated
for staging; Kagglehub excludes its standard ignored directories. The code,
MIST checkpoint, and separate extractor dataset are staged in
`retrieval_code_upload/`, `retrieval_checkpoint_upload/`, and
`retrieval_extractor_upload/`.
When the checkpoint is already inside `retrieval_checkpoint_upload/`, the
uploader stages a separate temporary copy instead and leaves the source intact;
temporary staging is removed after upload or dry-run.
The default MIST checkpoint must be named `mist_msg.pt`; use `--ckpt-file` to
choose another. A full push warns if no trained retrieval run exists. The
latest run is selected by checkpoint modification time. The four `--*-only`
options upload only the indicated dataset, not the trained retrieval model.

## Kaggle retrieval submission

`casmi-retrieval-submit-2026.ipynb` is explicitly intended to run as a Kaggle
notebook. After generating matching training latents and extractor state,
training the retrieval model, and pushing the assets above, upload the notebook
to Kaggle and use **Add Input** to attach:

- The CASMI competition data, including `test.parquet` and
  `sample_submission.csv`.
- `casmi26-retrieval-code` (`msbart.py` and `retrieval.py`).
- `casmi26-retrieval-extractor` (`latent_extractor.pt`).
- `casmi26-retrieval-latents` (`train_split.parquet`).
- `casmi26-retrieval-model` (a trained retrieval `.ckpt`).
- `prvsiyan/coconut-casmi26-candidates` (`coco_meta.pkl`; `coco_mass.npy`
  is checked for matching row count if present). COCONUT is not uploaded by
  `kaggle_push.py`.

The notebook resolves attached inputs under `/kaggle/input` and can run
offline. Its Python environment must have compatible dependencies; if RDKit is
not installed, attach a compatible RDKit wheel dataset so the notebook can
install it without internet access. Enable a Kaggle GPU for faster inference;
the notebook uses CUDA when available and otherwise falls back to CPU. The
MIST checkpoint dataset and MS-BART checkout are not required for submission.

Run the notebook cells in order. It loads the complete extractor state to
generate and cache test latents at `/kaggle/working/test_latents.npy`, merges
training-split and COCONUT candidates, and ranks candidates with the trained
retrieval model. It writes `/kaggle/working/submission.csv` with up to 25
semicolon-separated SMILES per molecule, using `CCO` when no candidate is
ranked. Review the notebook's output checks before submitting on Kaggle.

The extractor must be the one used to create the training latents for the
uploaded retrieval model. Regenerating latents with a new extractor requires
retraining the retrieval model and pushing the matching artifacts together.

The retrieval training notebook uses the attached checkpoint dataset on Kaggle.
Elsewhere, it downloads the dataset with `kagglehub`, using the configured Kaggle username.
If the dataset belongs to another account, set `KAGGLE_CHECKPOINT_DATASET` to
`owner/casmi26-retrieval-checkpoint` before running the data-preparation cell.

The MIST checkpoint does not contain all parameters of the current
`FrigidSpectraEncoder`: its output projection is newly initialized when the
extractor is loaded. Consequently, the MIST weights alone do not reproduce
previously generated latents; save and reuse the complete extractor state when
consistent new embeddings are needed.
