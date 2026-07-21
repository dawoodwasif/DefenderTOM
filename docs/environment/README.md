# Environment & dataset setup

This folder contains detailed, step-by-step instructions and helper scripts to prepare the environments and datasets required to run experiments in this repository.

Files:

- `setup_environment.md` — instructions to create a Python environment and install dependencies.
- `setup_dataset.md` — instructions to obtain and prepare datasets for the three benchmark environments.
- `helpers/download_data.py` — small Python helper to download dataset archives from configurable URLs.
- `helpers/prepare_dataset.py` — helper to extract and normalize datasets into the expected layout.

Follow the Quick Start instructions in the repository root README to begin. If you need bespoke dataset URLs or credentials, place them in an environment file and update the helper scripts' configuration (see `download_data.py` for details).
