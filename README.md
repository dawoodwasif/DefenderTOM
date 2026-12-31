# DefenderToM

> **Earlier version.** `defendertom/`, `configs/default.yaml`, `results_full_benchmark/`, `setup.py`, `test*.py` and `docs/environment/` belong to an earlier code base that the current study does not use. See `docs/README_previous_version.md`.

Does modelling what an attacker believes improve where a defender puts its decoys, and can the defender tell from what it sees whether that modelling is worth it?

This is protocol v4: when is it worth learning whether an attacker acts on its suspicion, does it still pay without knowing the attacker's rule, and can a defender tell in advance? Start with `docs/RESULTS_V4.md` and `docs/CLAIMS_V4.md`. All non-LLM experiments are finished and shipped (`results/v4`; earlier results in `results/v3`, `results/v2` and `results/nonllm` are unchanged; version 1 is in `archive/`). You run the language-model stage. **No GPU is needed.** The models run on the ARC gateway, and your machine only runs the simulator.

## Run it on Windows (PowerShell 5.1)

Open *Anaconda PowerShell Prompt* and run the lines one at a time. Get the code from GitHub (or unzip the project so that this README is at `C:\dtom\defendertom\README.md`):
```powershell
mkdir C:\dtom
cd C:\dtom
git clone -c core.longpaths=true --branch esorics-2027 --single-branch https://github.com/dawoodwasif/DefenderTOM.git defendertom
```

**1. Create the environment**
```powershell
cd C:\dtom\defendertom
conda create -n dtom python=3.10 -y
conda activate dtom
```

**2. Install dependencies**
```powershell
pip install -r requirements.txt
```

**3. Check the installation** (no network needed)
```powershell
python run_all.py --stage check
python run_all.py --stage test
python run_all.py --stage verify
```
`verify` replays shipped episodes and compares every number exactly. **Do not skip it.** If it reports `DIFF`, your machine does not reproduce the shipped runs; follow its message and rerun the non-LLM stage locally (a few hours) so that all comparisons stay paired.

**4. Configure the gateway**
```powershell
Copy-Item .env.example .env
notepad .env
```
Put your key after `LLM_API_KEY=`. Create one at https://llm.arc.vt.edu under Settings > Account > API keys. Never share this file.

**5. Test the connection** (VPN on)
```powershell
python run_all.py --stage connect
```
This lists the live models and sends one short request to each of the three configured ones. If a model is missing, change its `id` in `configs/models.yaml`. ARC's documentation listed GLM-5.3 and not GLM-4.5-Air on 28 December 2026, so the third model is GLM-5.3.

**6. Test the new pipeline without the network, then with five real games** (about 60 calls)
```powershell
python run_llm.py check
python run_llm.py replay --model primary --workers 5 --limit 5
python run_llm.py estimate --latency 20
```
`check` uses a stand-in model and writes to `results\mock` only. Replace 20 with the seconds per call you saw in step 5.

**7. Run the language-model experiments** (13,020 calls at most, about 11 h; `docs/LLM_EVALUATION.md`)

Open three windows. In each one: `cd C:\dtom\defendertom`, then `conda activate dtom`.
```powershell
# window 1, primary model, about 10.8 h
python run_llm.py replay --model primary --workers 8
python run_llm.py select --model primary
python scripts/fetch_external.py gt_engage
python run_external.py --env gte --stage llm --workers 8
python run_llm.py play --model primary --workers 8
```
```powershell
# window 2, about 1.5 h
python run_llm.py replay --model second --workers 4
python run_llm.py select --model second
```
```powershell
# window 3, about 1.5 h
python run_llm.py replay --model third --workers 4
python run_llm.py select --model third
```
Run the lines of a window one after the other. Stop with Ctrl+C at any time and give the same command again: finished games are kept, and answered requests come from the cache. If a command reports failed episodes, give it again before going on. `select` makes no calls; it fixes the settings for `play` from tuning games and must not be repeated with other data. ARC allows 10 requests at a time per model and 20 per user, so keep the total at 20 or below. Turn off sleep in Windows power settings. The GT-Engage code is downloaded because its licence does not allow bundling.

**8. Statistics and tables** (works at any point, also with partial results)
```powershell
python run_llm.py report
python run_all.py --stage analysis
```
The first writes `results\v4\llm\accuracy.csv` and `tests.csv`, sorted by the five questions of `docs/LLM_EVALUATION.md`. The second covers GT-Engage and v2. It writes to `results\analysis`: `comparisons.csv` (paired tests), `means.csv`, `beliefs.csv`, `llm_usage.csv`, `phi.csv` (accuracy of phi), `regret.csv`, `ext_*.csv` (external environments), figures as PDF and PNG, tables as `.tex`.

**Note on the forecast score.** `report` writes a wrong log loss for language models, because the stored forecasts cover critical hosts only. Use `python scripts/llm_tables.py` instead, and see `docs/RESULTS_LLM.md`. It reads the full forecasts in `results/v4/llm_full`, which `python scripts/export_llm_forecasts.py` recovered from the response cache without any call. `python scripts/match_identical_prompts.py` then gives every epoch the recorded answer to its prompt.

## If time runs short

Window 1 is in order of importance. The replay alone answers questions 1 to 4 on fixed histories; with windows 2 and 3 also question 5. GT-Engage adds belief accuracy in an environment we did not build. The closed loop (`play`) comes last because 40 seeds show large differences only.

## Repeat protocol v4 (optional, results are shipped)

```powershell
python -m pytest -q tests/test_robust.py
python -m dtom.robust.analysis
python -m dtom.robust.figures
python scripts/results_v4_doc.py
```
These read the shipped results. To run a stage again, move its files out of `results/v4/confirm` first: `python -m dtom.robust.confirm alloc` (about an hour), `predict`, then `outcomes`; `decept-predict`, `decept-outcomes` and `decept` in the DECEPT-RL environment. Retraining the opponent models: `pip install -r envs/requirements-train.txt`, then `python -m dtom.robust.learn` and `python -m dtom.robust.learn varied`. Retrained weights differ slightly between machines and get a new fingerprint, so results from different weights are never mixed.

## Repeat protocol v3 (optional, results are shipped)

```powershell
python -m pytest -q tests/test_adapt.py tests/test_theory.py
python -m dtom.adapt.confirm alloc
python -m dtom.adapt.analysis confirm
python -m dtom.adapt.tables
python -m dtom.adapt.figures
python scripts/results_v3_doc.py
```
`confirm` skips finished cells, so with the shipped files it returns at once. To rerun from nothing, move `results/v3/confirm/alloc` away first (about 20 min). DECEPT-RL (`confirm decept`), GT-Engage (`gte`) and YAWNING TITAN (`yt`) need the environments below. The exploratory sweep is `python -m dtom.adapt.explore`.

## Repeat the external experiments (optional, results are shipped)

Each environment has its own Python environment, so nothing touches `dtom`:
```powershell
python scripts/fetch_external.py
python run_external.py --env gte --stage check

conda create -n dtom-decept python=3.10 -y
conda activate dtom-decept
pip install -r envs/requirements-decept.txt
python run_external.py --env decept --stage check
```
YAWNING TITAN needs gym 0.21 and old packaging tools; the install order is at the top of `envs/requirements-yt.txt`. Without `--stage check` the commands continue the report runs, which are complete. The trained PPO baselines are in `models/`.

## Rules the code enforces

- Results carry a fingerprint of the code and protocol. The analysis reads only matching results. **Editing a prompt invalidates language-model results only. Editing any file in `CORE` (`dtom/runner.py`) invalidates everything.**
- Mock answers exist only for `check` and the tests. They are stored under `results/mock` and the analysis rejects them.
- A failed request is retried and then the episode is dropped and rerun. Nothing is filled in.

## Layout

| Path | Content |
|---|---|
| `dtom/envs/cage.py` | Official CAGE-4 behind a strict defender view; scoring is separate |
| `dtom/envs/attackers.py` | Official attacker, repaired attacker, decoy avoider |
| `dtom/envs/alloc.py` | Abstract allocation game (secondary) |
| `dtom/containment.py` | Response playbook shared by all methods |
| `dtom/beliefs.py`, `dtom/decision.py` | Estimators and the single decision rule |
| `dtom/methods.py` | Method registry (B1 to B7, adaptive methods, references) |
| `dtom/ext/`, `run_external.py` | Adapters, planners and runner for GT-Engage, DECEPT-RL and YAWNING TITAN |
| `envs/`, `scripts/fetch_external.py` | Their Python environments and pinned downloads |
| `scripts/run_keep.py` | Published CAGE-4 defender KEEP as an outside reference |
| `dtom/robust/`, `run_llm.py`, `models/alloc/` | Protocol v4: learned opponent models, robust static policies, pilot test, language-model evaluation |
| `dtom/adapt/` | Protocol v3: estimators, fast CAN-Alloc, both stages, analysis, figures, tables |
| `dtom/llm/` | Client, cache, rate limit, prompts, output validation |
| `configs/` | Protocol, experiments, models, analysis plan |
| `docs/` | Start with `RESULTS_V4.md` and `CLAIMS_V4.md`; then `PROTOCOL_V4.md`, `LLM_EVALUATION.md`; for v3 `RESULTS_V3.md`, `CLAIMS_V3.md`, `V3_EXPLORATORY.md`, `PROTOCOL_V3.md`, `THEORY.md` (proofs), `RESULTS.md` (v2), `ADAPTIVE_DEPTH.md` (v2 derivation), `EXTERNAL_ENVIRONMENTS.md`, `METHODOLOGY.md`, `DEVIATIONS.md`, `STATUS.md` |
| `third_party/cage-challenge-4` | Official simulator, commit 8c3c50c, MIT/CC0, unmodified |

Repeat the tuning with `python scripts/tune.py`, `scripts/tune_filter.py` and `scripts/tune_phi.py cage`.
