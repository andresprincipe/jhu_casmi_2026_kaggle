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
