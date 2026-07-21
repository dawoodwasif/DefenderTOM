# DefenderToM

Project overview
----------------

DefenderToM is a research codebase for studying intrusion response formulated
as planning in belief space using recursive theory-of-mind. The repository
implements the `DefenderToM` agent, several baseline defenders, attacker
suites, environment adapters, and scripts for training, evaluation, and
ablations.

This repository is intended for reproducible research. It does not ship with
precomputed results; the `results/` directory is intentionally empty. To
produce numbers, run the training and evaluation scripts described below.

Quick pointers
--------------

- Environment and dataset setup: see `docs/environment/README.md`.
- Python dependencies: `requirements.txt`.
- Smoke tests: `tests/test_smoke*.py` (quick verification of the pipeline).

Supported environments
----------------------

- CAN-Defender (automotive)
- Enterprise (CAGE-4 / CybORG adapter — optional)
- ICS-Grid (SCADA)

Installation (short)
--------------------

Recommended: create an isolated Python environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate   # or .\.venv\Scripts\Activate.ps1 on Windows
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

See `docs/environment/setup_environment.md` for alternative workflows (conda,
GPU setup) and verification steps.

Running a quick smoke check
--------------------------

Run the smoke tests to verify the core components import and run:

```bash
pytest -q tests/test_smoke.py
```

If the smoke tests pass, the basic environment is ready.

Usage examples
--------------

Train a single method (example):

```bash
python scripts/train_all.py --out-dir results/ --seeds 0 --envs can_defender --methods defender_tom_k1
```

Run a compact end-to-end sanity check:

```bash
python scripts/reproduce_all.py --out-dir results_smoke/ --seeds 0 --envs can_defender --smoke
```

Full reproduction pipeline and evaluation scripts are available under
`scripts/` (see file headers for options). Aggregated artifacts are written to
`results/tables/` and `results/figures/` by the pipeline.

Notes and best practices
------------------------

- Do not commit large datasets or checkpoints into the repository. Use the
  provided `.gitignore` and store datasets outside the repo or in a configured
  `DEFENDERTOM_DATA_DIR`.
- CAGE-4 / CybORG integration is optional and requires extra validation — see
  `docs/environment/README.md` for guidance.
- For questions or issues, open an issue in the project's tracker; include the
  smoke test output and your environment details.

License & attribution
---------------------

This repository is provided for research purposes. See `LICENSE` for the
project license information.

