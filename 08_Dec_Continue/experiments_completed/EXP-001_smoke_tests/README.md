# EXP-001 — Baseline smoke tests (2 epochs, MELD)

**Status**: completed (EvoGraph-Former: blocked)
**Dates**: 2026-12-06
**PhD objective(s)**: prerequisite for objectives 2 & 4 — prove setups before full runs
**Hardware**: NVIDIA L4 (23,034 MiB, driver 580.82.07, CC 8.9), 12 vCPU / 53 GB RAM,
torch 2.0.0+cu118, python 3.10 venv

## Why

Before committing GPU-hours to full reproductions, each baseline's environment,
data path, and metric plumbing had to be proven on a 2-epoch MELD run. A smoke
PASS means "the pipeline executes and produces sane numbers", not "the score is
meaningful".

## How

Harness: `exp1_smokeTest/` — `cells.py` is the source of truth, `build.py`
emits `exp1_smoke.ipynb` + flat `smoke.py` for `colab run`/`colab exec`.
Launchers handle Colab capacity (`try_gpus.sh` walks L4→T4→G4→A100→H100),
credential injection (`--env`, no secrets in the notebook), orphan-session
release, and result fetch-back.

| | AMB-DSGDN | DiGemo | EvoGraph-Former |
|---|---|---|---|
| Entry point | `train.py` (importable) | `run.py` (not importable → patched `run_smoke.py`) | `main.py -run_type train` |
| Data | `datasets/amb-dsgdn/meld_multimodal_features.pkl` | `datasets/digemo/meld_multi_features.pkl` | missing inputs (below) |
| Recipe | `run_meld.sh` verbatim, epochs 20→2 | README/`run.py` verbatim, epochs 50→2, seeds 10→1, `plot_tsne` disabled | — |
| Upstream edits | none (cell makes `./MELD/` dir first — `train.py:465` never creates it) | generated patched copy only | — |

Pass criteria per baseline: exit 0, ≥2 epoch lines parsed, finite losses,
numeric test score.

## Outcome

Both runnable baselines PASS. AMB epoch-1/2 wF1 (59.52 / 62.47) lands within
0.09 of the published trajectory (59.61 / 62.44 / 63.75@ep5), and params
12,481,973 match the paper exactly — setup is correct. Two consecutive runs
were byte-identical (deterministic on this hardware). DiGemo at 2 epochs
predicts only `neutral` (wF1 31.27 is collapse, not a score). EvoGraph-Former
could not run — see Caveats.

## Results (detail)

`results/RESULTS.md` — full per-baseline table, environment pins, and the
published-trajectory comparison.

## Interpretation

The plumbing is proven end-to-end: R2 download → author code → metrics →
result JSON back to the local folder. Everything EXP-002 needed was de-risked
here. The DiGemo neutral-collapse at 2 epochs also taught the key lesson that
short runs validate execution only.

## Artifacts

| What | Where |
|---|---|
| Run record | `exp1_results.json` (in `../exp1_smokeTest/`) |
| Harness + launchers | `../exp1_smokeTest/` — see `code/SOURCES.md` |
| Human doc | `../exp1_smokeTest/README.md` |

## Caveats

- **EvoGraph-Former blocked**: every `-run_type train` deletes
  `encoded_data.pkl` and rebuilds it from `meld_data_0610.pkl`,
  `meld_text/*.csv`, `sentiment_labels_*.json` — none on R2 or disk; the
  authors' Drive folder held only the derived cache. `runner.py:54` also
  hardcodes `./pretrained_model/pytorch_model.bin` and `main.py:102-105`
  needs a `gat_config` block stock T5-base lacks. Inputs shopping list is in
  `../../experiments_ongoing/evo_graph_former.md`.
- DiGemo needs a GPU (`mp.spawn(nprocs=cuda.device_count())`); AMB runs on CPU.
- torch pinned to 2.0.0+cu118 deliberately (covers sm_75/80/89); upstream pins
  not followed — documented in `../exp1_smokeTest/README.md`.
