# CASMI 2026 Kaggle Project

## Files

| File | Description |
| --- | --- |
| `.gitignore` | Excludes credentials, downloaded data, environments, and generated files. |
| `README.md` | Project setup and training instructions. |
| `casmi_model_utils.py` | Dataset, data module, and neural-network component definitions. |
| `casmi_processing.py` | Processes spectra and tokenizes molecular SMILES. |
| `casmi_submit_2026.ipynb` | Kaggle submission and prediction notebook. |
| `casmi_train_2026.ipynb` | Notebook workflow for training the model. |
| `casmi_train_2026.py` | Command-line training script; saves checkpoints and optionally uploads them to Kaggle. |
| `denovo.py` | PyTorch Lightning de novo model and training logic. |
| `kaggle_push.py` | Pushes the inference modules and latest checkpoint files to Kaggle datasets. |
| `original-casmi-denovo-tutorial.ipynb` | Original CASMI de novo tutorial notebook. |
| `requirements.txt` | Python dependencies for the project. |
| `setup_git.sh` | Configures Git and persistent SSH for a Run:ai container. |

## Setup

From the repository root:

```bash
cd DNNs/jhu_casmi_2026_kaggle
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Accept the CASMI competition rules on Kaggle. Before training, configure
credentials in `~/.kaggle/kaggle.json` or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
Keep credentials private.

## Persistent training with `nohup`

To keep training after closing your terminal or disconnecting SSH, run this on
an always-on remote machine or cloud VM, from the project directory with `.venv`
activated:

```bash
nohup python -u casmi_train_2026.py --max-epochs 3 > train.log 2>&1 < /dev/null &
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
| `--max-epochs N` | `1` | Number of training epochs |
| `--run-name NAME` | `tutorial_notebook` | Name used for checkpoint and log folders |
| `--working-dir PATH` | `./kaggle/working` | Where data, checkpoints, and logs are written |
| `--no-upload` | off | Train only; skip the Kaggle uploads |

Pass options after the script name. Hyperparameters and the training-set cap are
configured in `casmi_train_2026.py`.

## Pushing to Kaggle without retraining

`kaggle_push.py` uploads the inference modules and the latest checkpoint files
to Kaggle datasets. It only needs `kagglehub` and the same credentials as
training. Training writes `tokenizer.json` and `model_config.json` next to the
checkpoints; runs trained before that change lack them and cannot be pushed.

```bash
python kaggle_push.py                    # code + latest run's checkpoint
python kaggle_push.py --code-only        # only the inference modules
python kaggle_push.py --checkpoint-only  # only the checkpoint files
python kaggle_push.py --run-name NAME    # a specific run (default: most recent)
python kaggle_push.py --dry-run          # stage the files, upload nothing
```

| Dataset | Contents |
| --- | --- |
| `<username>/casmi26-denovo-checkpoint` | `best.ckpt`, `last.ckpt`, `tokenizer.json`, `model_config.json` |
| `<username>/casmi26-denovo-code` | `denovo.py`, `casmi_model_utils.py`, `casmi_processing.py` |

Use `--working-dir PATH` if training wrote to a non-default location. In a
Kaggle notebook the files appear under `/kaggle/input/<dataset-slug>/`.
