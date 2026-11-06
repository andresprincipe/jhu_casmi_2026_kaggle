# CASMI 2026 Kaggle Project

## Setup

After cloning the repository, open a terminal in this directory and create a
virtual environment:

```bash
cd DNNs/jhu_casmi_2026_kaggle
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file includes these specialized requirements:

```text
lightning
tokenizers
rdkit==2026.3.3
kagglehub
tensorboard
```

It also includes the other packages imported directly by the notebook and
project modules. `ipywidgets` is included for notebook widget support; the
training notebook uses a stdout-based progress callback so progress remains
visible in VS Code even when widget rendering is unavailable.

## Device selection

The notebook selects an accelerator in this order:

1. CUDA, when an NVIDIA GPU is available
2. MPS, when an Apple Silicon GPU is available
3. CPU as a fallback

Training and prediction use the selected accelerator consistently.

## Kaggle credentials

The notebook expects a `kaggle.json` file in this directory. The setup cell
copies it to `~/.kaggle/kaggle.json` and applies restricted file permissions.
Do not commit `kaggle.json` or share its contents.

## Training script

`casmi_train_2026.py` is the script version of `casmi_train_2026.ipynb`. It
downloads the competition data, trains the model, and uploads the results to
Kaggle as two datasets:

- `casmi26-denovo-checkpoint`: `best.ckpt`, `last.ckpt`, `tokenizer.json`, and
  `model_config.json`
- `casmi26-denovo-code`: `denovo.py`, `casmi_model_utils.py`, and
  `casmi_processing.py`

Accept the competition rules on Kaggle before the first run so the data can be
downloaded.

Training can take hours, so run it inside a `tmux` session. The job keeps
running if your notebook tab, SSH connection, or terminal closes, and you can
reattach to it later.

### Run in tmux (Google Colab)

Select a GPU runtime, then run these notebook cells. Colab runtimes are
Linux, so `tmux` installs with `apt`.

1. Clone the repo, install dependencies, and install tmux:

```python
import getpass
token = getpass.getpass("GitHub Personal Access Token: ")
!git clone https://{token}@github.com/andresprincipe/jhu_casmi_2026_kaggle.git
%cd jhu_casmi_2026_kaggle
!python -m pip install -q -r requirements.txt
!apt-get install -y -q tmux
```

2. Write your Kaggle credentials. A detached tmux session cannot answer the
   credential prompt, so do this before starting the job (skip it if
   `~/.kaggle/kaggle.json` already exists):

```python
import json, os
username = input("Kaggle username: ")
key = getpass.getpass("Kaggle API key: ")
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
path = os.path.expanduser("~/.kaggle/kaggle.json")
with open(path, "w") as f:
    json.dump({"username": username, "key": key}, f)
os.chmod(path, 0o600)
```

3. Start training in a detached session named `train`, logging to
   `train.log`:

```python
!tmux new-session -d -s train "python -u casmi_train_2026.py 2>&1 | tee train.log"
```

4. Check on it from any cell, even after the training cell has returned:

```python
!tmux ls                                   # is the session still running?
!tmux capture-pane -p -t train | tail -20  # current screen contents
!tail -c 2000 train.log                    # recent log output
```

If you have a Colab terminal (available on paid plans), you can instead run
`tmux attach -t train` there to watch live output; press `Ctrl-b` then `d` to
detach again.

The session ends when the script finishes, including the Kaggle uploads. The
runtime must stay connected, because Colab deletes idle or disconnected
runtimes along with the tmux session.

### Run in tmux (local or remote machine)

```bash
cd DNNs/jhu_casmi_2026_kaggle
source .venv/bin/activate        # created in the Setup section above
tmux new-session -s train        # opens a new tmux session and attaches to it
python -u casmi_train_2026.py 2>&1 | tee train.log
```

Detach with `Ctrl-b` then `d`; the job keeps running. Useful commands:

| Command | Purpose |
| --- | --- |
| `tmux ls` | List running sessions |
| `tmux attach -t train` | Reattach to the training session |
| `tmux kill-session -t train` | Stop the session and the job |
| `tail -f train.log` | Follow the log without attaching |

When attached, the script can ask you to paste your Kaggle credentials (see
below), which works because tmux provides a real terminal.

### Kaggle credentials

The script looks for credentials in this order:

1. An existing `~/.kaggle/kaggle.json`
2. The `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables, or Colab
   secrets with the same names (Colab secrets are only readable when the
   script runs inside the notebook kernel via `%run casmi_train_2026.py`)
3. A hidden prompt asking you to paste the `kaggle.json` contents (only in an
   interactive terminal or `%run`, so not in a detached tmux session)

For a short run without tmux in Colab, `%run casmi_train_2026.py` also works.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--max-epochs N` | `1` | Number of training epochs |
| `--run-name NAME` | `tutorial_notebook` | Name used for checkpoint and log folders |
| `--working-dir PATH` | `./kaggle/working` | Where data, checkpoints, and logs are written |
| `--no-upload` | off | Train only; skip the Kaggle uploads |

Pass options after the script name, for example:

```bash
python -u casmi_train_2026.py --max-epochs 3 --run-name run2 2>&1 | tee train.log
```

Hyperparameters, `MAX_LEN`, and `MAX_TRAIN_SPECTRA` (the training-set cap) are
constants at the top of the script. Each upload adds a new version to the
existing Kaggle dataset.
