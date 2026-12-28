# DefenderToM

Does modelling what an attacker believes improve where a defender puts its decoys, and can the defender tell from what it sees whether that modelling is worth it?

This is protocol v2 (adaptive depth, three external public environments). The non-LLM experiments are finished and shipped in `results/nonllm` and `results/v2`. Version 1 is untouched in `archive/`. You run the language-model stage. **No GPU is needed**: the models run on the ARC gateway, and your machine only runs the simulator.

## Run it on Windows (PowerShell 5.1)

Unzip to a short path such as `C:\dtom`, open *Anaconda PowerShell Prompt*, and run the lines one at a time.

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

**6. Small real run first** (about 60 calls)
```powershell
python run_all.py --stage llm --resume --exp A1 --limit 5
python run_all.py --stage estimate --latency 20
```
The first job uses real calls. Replace 20 with the seconds per call you saw in step 5.

**7. Run the language-model experiments** (about 17,400 calls, `docs/STATUS.md`)
```powershell
python run_all.py --stage llm --resume
python scripts/fetch_external.py gt_engage
python run_external.py --env gte --stage llm --workers 8
```
The second line downloads the public GT-Engage code (not in this ZIP because of its licence). Stop with Ctrl+C at any time and give the same command to continue. Finished episodes are never repeated, and answered requests are served from the cache.

To use the three models' separate limits, open three windows and run one model in each:
```powershell
python run_all.py --stage llm --resume --model primary --workers 8
python run_all.py --stage llm --resume --model second --workers 4
python run_all.py --stage llm --resume --model third --workers 4
```
Start GT-Engage after the primary model has finished, since it uses the same model. ARC allows 10 requests at a time per model and 20 per user, so keep the total at 20 or below. Turn off sleep in Windows power settings.

**8. Statistics, figures and tables** (works at any point, also with partial results)
```powershell
python run_all.py --stage analysis
```
Everything lands in `results\analysis`: `comparisons.csv` (paired tests), `means.csv`, `beliefs.csv`, `llm_usage.csv`, `phi.csv` (accuracy of phi), `regret.csv`, `ext_*.csv` (external environments), figures as PDF and PNG, tables as `.tex`.

## If time runs short

Run in this order and stop where you must: `--exp A1`, then GT-Engage, then `--exp C4L`, `--exp A6`, `--exp C1`. A1 decides adaptive against fixed depth. GT-Engage scores second-order beliefs against an attacker's own numbers in an environment we did not build. C1 comes last: `docs/RESULTS.md` shows why CAGE-4 outcomes will probably not separate the methods.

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
| `dtom/llm/` | Client, cache, rate limit, prompts, output validation |
| `configs/` | Protocol, experiments, models, analysis plan |
| `docs/` | Start with `RESULTS.md`; then `ADAPTIVE_DEPTH.md` (derivation), `EXTERNAL_ENVIRONMENTS.md`, `METHODOLOGY.md`, `PAPER_OUTLINE.md`, `DEVIATIONS.md`, `STATUS.md` |
| `third_party/cage-challenge-4` | Official simulator, commit 8c3c50c, MIT/CC0, unmodified |

Repeat the tuning with `python scripts/tune.py`, `scripts/tune_filter.py` and `scripts/tune_phi.py cage`.
