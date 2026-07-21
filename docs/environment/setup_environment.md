# Setup: Python environment

Prerequisites
- Python 3.9 or 3.10 (3.8 may work in some cases)
- pip
- (Optional) conda

1) Create a virtual environment (recommended)

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2) Optional: use conda

```bash
conda create -n defendertom python=3.10
conda activate defendertom
pip install -r requirements.txt
```

3) GPU / drivers

- This repository can use GPU-accelerated training in places. Install CUDA and the matching PyTorch/CUDA wheel according to your platform if needed. See PyTorch's official instructions.

4) Environment variables

- `DEFENDERTOM_DATA_DIR` — (optional) path where datasets will be stored. Default: `./data`
- `DEFENDERTOM_RESULTS_DIR` — (optional) path for large experiment outputs. Default: `./results`

5) Quick verification

Run the smoke tests:

```bash
pytest -q tests/test_smoke.py
```

If tests fail, follow the error messages to install any missing system dependencies. Contact the maintainers via the issue tracker for guidance.
