# Setup: datasets and environment assets

This document explains how to obtain and prepare the datasets and environment assets required to run experiments for the three benchmark environments used in this repository:

- CAN-Defender (automotive)
- Enterprise (CAGE-4-style)
- ICS-Grid (SCADA)

Folder layout expected by the code

```
data/
  can_defender/
    raw/        # original archives
    processed/  # extracted and normalized files
  enterprise/
    raw/
    processed/
  ics_grid/
    raw/
    processed/
```

Download datasets

1) Configure `DEFENDERTOM_DATA_DIR` or create `./data` in the repo root.

2) Use the helper script to download (placeholders used where URLs are private):

```bash
python docs/environment/helpers/download_data.py --dataset can_defender --out data/can_defender/raw
python docs/environment/helpers/download_data.py --dataset enterprise --out data/enterprise/raw
python docs/environment/helpers/download_data.py --dataset ics_grid --out data/ics_grid/raw
```

If your dataset URLs are private, update the `DATA_SOURCES` dict in the script or set environment variables with credentials.

Prepare datasets

Run the preparation helper to extract and normalize file names and directory layout:

```bash
python docs/environment/helpers/prepare_dataset.py --in data/can_defender/raw --out data/can_defender/processed
python docs/environment/helpers/prepare_dataset.py --in data/enterprise/raw --out data/enterprise/processed
python docs/environment/helpers/prepare_dataset.py --in data/ics_grid/raw --out data/ics_grid/processed
```

Notes on data licensing and privacy

- This repository does not include proprietary or sensitive datasets. If using private data, ensure you have the right to store and process it.
- Do not commit raw dataset archives or large checkpoints into the repository. Use the `.gitignore` rules provided.
