# Nested Embeddings for Socioeconomic Targets: Matryoshka-style Neural Representations of U.S. Human Geography

This project learns a compact, **nested ("Matryoshka") embedding of every census tract in
the contiguous US**. The first *m* dimensions of the embedding, for any *m* from 1 to 128,
are themselves a usable summary of the tract's socioeconomic profile: measured by how well
they predict 389 variables from the American Community Survey (ACS 2020-2024) across
demographics, economic outcomes and housing. Small prefixes give a coarse, cheap
representation; longer ones add detail.

Stanford CS230 (Deep Learning), Autumn 2026. Abhinav Ganesh, Anthony Chen, Cathy Zhang.
The submitted proposal and milestone are in [`context/submitted_reports/`](context/submitted_reports/).

## Result

Evaluated once, on **held-out PUMAs**: 8,368 tracts in 245 PUMAs whose census values were
never used for training or for any choice of settings, with a buffer of each test tract's 8
nearest neighbors removed from training.

| Method | Headline mean R^2 (18 variables) | Mean R^2, all 153 scored targets |
|---|---|---|
| **Our Matryoshka MLP** (POI + HGI-64 input, *m* = 128) | **0.650** | **0.399** |
| Ridge on the same input | 0.523 | 0.300 |
| Chunked-penalty ridge on MIND (3072-d) | 0.298 | 0.167 |
| Inverse-distance weighting on coordinates | 0.287 | 0.163 |

Against each baseline, a paired PUMA-block bootstrap interval excludes zero (vs. same-input
ridge: +0.127 [+0.117, +0.142]), and ours is better in all four Census regions. CV and
held-out scores agree within 0.02 for every method. Caveats: one seed; learning rate,
dropout and weight decay were tuned on the MIND input, not the final one; and HGI's
self-supervised pretraining saw every tract's POIs, held-out tracts included (no census
labels), so that step is transductive. The protocol was fixed before the run; it and the
full result are D9 in [`docs/design-decisions.md`](docs/design-decisions.md).

## How the project evolved (read this first)

The proposal and milestone used **MIND**, a pretrained encoder that maps a coordinate to a
3072-d embedding of the physical environment, as the model's input. MIND plateaued at about
0.17 CV R^2: it changes very little between neighboring tracts (about 0.04 SD over a median
1.5 km), so it can't tell apart neighbors whose census profiles differ (D10).

The final input is **222 POI-distance features from Overture Places plus a 64-d HGI graph
embedding of each tract's points of interest**, 286-d in all. MIND remains as a baseline,
which is why many scripts default to it and many decisions discuss it.

| Input, model (CV, mean R^2 over the 150 kept training targets) | R^2 |
|---|---|
| Coordinates, inverse-distance weighting | 0.162 |
| MIND (width 128), Matryoshka MLP | 0.176 |
| HGI-64, Matryoshka MLP | 0.251 |
| POI-distance, ridge | 0.259 |
| POI + HGI-64, ridge | 0.290 |
| **POI + HGI-64, Matryoshka MLP** | **0.380** |

These are validation-fold means over 150 targets; the result table above is held-out means
over 18 headline variables (or 153 targets). Compare within a table, not across them. Source:
[`src/notebooks/hgi_vs_poi_pertarget.ipynb`](src/notebooks/hgi_vs_poi_pertarget.ipynb).

## The model

An MLP (286 -> 512 -> 512 -> 128) maps a tract's input features to a 128-d embedding. A
linear head on each prefix *m* = 1, 2, 4, ..., 128 predicts the training targets, and the
heads' losses are summed with equal weight, so every prefix is trained to be useful on its
own (D1, D2). Training uses AdamW (lr 1e-3, weight decay 1e-2, dropout 0.3), early stopping
on held-aside PUMAs, and the 150 targets left after removing noisy and rare ones (D12). The
embedding is then frozen and scored by ridge probes on its first *m* dimensions, for every
*m* (U5).

## What's in this repository

```
src/data_retrieval/  Census download and cleaning, tract points, MIND cache, the
                     train/test split, target analysis, headline-variable selection
src/modeling/        data loader, baselines, POI-distance and HGI features, the
                     Matryoshka MLP, analyses, the one-time held-out evaluation
src/notebooks/       exploratory analyses; start with hgi_vs_poi_pertarget.ipynb
docs/                design decisions D1-D17, glossary, data inventory, AWS notes,
                     AI-usage log
data/                gitignored; layout and sources in data/README.md
context/             the submitted proposal and milestone reports
src/poc/             a smoke test of the team's EC2/S3 setup; not part of the research
```

Each code folder has its own README with per-script usage:
[`src/data_retrieval/`](src/data_retrieval/README.md), [`src/modeling/`](src/modeling/README.md).

## Pipeline

```mermaid
flowchart LR
  A["Census API: 26 ACS tables"] --> B["acs_national.py: tract targets"]
  B --> S["build_splits.py: held-out PUMAs, buffer, CV folds"]
  S --> T["analyze_targets.py, select_variables.py"]
  O["Overture Places"] --> P["build_poi_cache.py: POI-distance"]
  O --> H["run_hgi_training.sh: HGI-64"]
  P --> C["build_combined_cache.py: 286-d input"]
  H --> C
  C --> M["run_mlp.py: Matryoshka MLP + probes"]
  T --> M
  M --> E["heldout_eval.py: run once"]
```

## Quickstart: install and run the tests (no data needed)

```bash
git clone https://github.com/Abhi-Gan/nest.git && cd nest
python3.12 -m venv .venv && source .venv/bin/activate   # geopandas 1.2 needs Python >= 3.11
pip install -r requirements.txt

cd src/data_retrieval
python test_splits.py && python test_target_analysis.py && python test_rebuild_check.py
cd ../modeling
python test_modeling.py && python test_heldout.py && python test_combined_cache.py
python test_mlp.py   # the MLP's tests; needs TensorFlow (in requirements.txt), a few minutes
```

Every test runs offline on synthetic data and writes only to a temporary folder; the full
list is in each folder's README. A conda environment works too (`conda create -n cs230
python=3.12`, then the same `pip install`); avoid Anaconda's base environment, whose
compiled packages break pyarrow.

Extra packages, only for specific steps: `onnx` (the build tests in
`test_mind_cache.py`, which skip without it), and
[`requirements-gpu.txt`](requirements-gpu.txt) (PyTorch for HGI, CUDA TensorFlow) on a GPU
machine. `duckdb` and `overturemaps` are in `requirements.txt` itself, not called out here
as extras: `run_hgi_semantic_training.sh` invokes the Overture pull automatically as part
of an unattended job, so they're no longer skippable the way they were when the only
caller was a manually-run script.

## Reproducing from public sources (no AWS needed)

The team kept built data and runs in a private S3 bucket, but every input is public. In
order, from the repository root unless a `cd` says otherwise:

```bash
# 1. ACS targets, split, target analysis, headline variables (src/data_retrieval/README.md)
export CENSUS_API_KEY=...        # free: https://api.census.gov/data/key_signup.html
cd src/data_retrieval
python acs_national.py           # 30-90 min the first time; resumable
python build_splits.py           # held-out PUMAs, buffer k = 8, 5 CV folds, seed 0
python analyze_targets.py
python select_variables.py --split-file ../../data/processed/splits/splits.parquet --write-variables
cd ../..

# 2. POI-distance features; also writes data/raw/overture_poi/places_conus.parquet
pip install duckdb
python src/modeling/build_poi_cache.py --release 2026-11-18.0

# 3. HGI-64 (GPU; expects the venv at .venv/ and the Census tract boundaries)
mkdir -p data/raw/ref && curl -o data/raw/ref/cb_2024_us_tract_500k.zip \
  https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_tract_500k.zip
pip install -r requirements-gpu.txt
bash src/modeling/run_hgi_training.sh   # writes data/runs/<job id>/embeddings/hgi_cache.npz

# 4. The combined 286-d input
python src/modeling/build_combined_cache.py \
  --cache data/processed/poi_distance_features/poi_cache.npz \
  --cache data/runs/<job id>/embeddings/hgi_cache.npz

# 5. The final model on the CV folds (CPU is fine)
python src/modeling/run_mlp.py --split-file data/processed/splits/splits.parquet \
  --input-kind raw --cache data/processed/poi_hgi_combined/combined_cache.npz \
  --hidden 512,512 --dropout 0.3 --weight-decay 0.01 --lr 0.001
```

Notes:

- `--release 2026-11-18.0` matches our Overture data. Without it, the script pulls the
  latest release, which gives slightly different features.
- `run_hgi_training.sh` ends by uploading to the team's bucket. Without access, that step
  fails and the outputs stay in `data/runs/<job id>/`.
- The MIND baselines also need `python tract_points.py && python build_mind_cache.py` in
  `src/data_retrieval/` (it downloads MIND's weights from Hugging Face).
- The held-out evaluation needs CV runs of the three baselines, then reads the test set
  once. These are the commands `src/modeling/run_heldout_eval.sh` runs:

  ```bash
  python src/modeling/run_poi_baseline.py --split-file data/processed/splits/splits.parquet \
    --cache data/processed/poi_hgi_combined/combined_cache.npz
  python src/modeling/run_ridge_baseline.py --split-file data/processed/splits/splits.parquet \
    --gammas 1,3,10,100,1000
  python src/modeling/run_coordinate_baseline.py --split-file data/processed/splits/splits.parquet
  python src/modeling/heldout_eval.py --check --mlp data/runs/<MLP run> \
    --ridge-input data/runs/<ridge run> --ridge-mind data/runs/<MIND ridge run> \
    --idw data/runs/<IDW run>
  python src/modeling/heldout_eval.py --final ...   # the same runs
  ```

- Expect small differences from our numbers: a different Overture release, machine or
  library version changes the inputs or the arithmetic, and we report one seed. On the same
  machine and inputs, our MLP runs reproduced exactly (D17).

## Status

What's established (each with its D-entry in [`docs/design-decisions.md`](docs/design-decisions.md)):

- **Geographic generalization (criterion (iv)): met.** The held-out result above (D9).
- **Dimensions needed (RQ1):** every variable reaches 90% of its best R^2 within the first
  42 of 128 dimensions (median 14.5), and that ordering is stable across seeds (Kendall
  tau-b 0.868). The proposal's hypothesis that spatially smooth variables need fewer
  dimensions is **not supported**: Spearman -0.06 [-0.44, +0.09] against Moran's I (D16).
- **Held-out families (RQ3, supplementary):** an embedding trained with a whole family's
  targets withheld still predicts that family better than ridge on the full input (+0.035
  to +0.041 R^2) and keeps 84-91% of the all-families R^2. Validation folds only (D17).
- **Inputs:** multi-point tract representations don't help (D10); truncating MIND helps a
  little (D11); POI + HGI-64 beats every other input tried.

Still open or out of scope:

- Criterion (i), equal-size comparisons with PCA and reduced-rank regression, and the
  predict-then-compress baseline (D3) were cut from scope (D9, revised 11/24).
- Criterion (iii)'s autocorrelation control: the proposed version passes, but its
  definition is still the team's to confirm (issue #20, D16).
- Criterion (ii), fixed-size (non-Matryoshka) models: `run_mlp.py --single-head` exists;
  no result is recorded in the docs.
- The MIND-reconstruction term (D4) is a stretch goal that was not run.
- Tests for the POI and HGI feature code, which builds the final model's input (see
  Contributing).

## Reading the docs

Start with [`docs/README.md`](docs/README.md), which gives a reading order. The docs use
short IDs throughout: **D1-D17** are design decisions, **U1-U6** are decisions that were
once open, **A-F** and **C1-C4** are datasets in the data inventory, and **#NN** are GitHub
issues. [`docs/glossary.md`](docs/glossary.md) defines them and every project term (fold
buffer, headline variable, dims-to-90%, ...). Run ids such as
`20261130-051700-mlp-split-w286g1-pruned-0206b0` refer to runs in the team's S3 bucket;
the glossary explains how to read them.

## Contributing

- **Decide before you look.** Thresholds, selection rules and success criteria are written
  into `docs/design-decisions.md` before the experiment that uses them runs, and the
  held-out PUMAs' targets are read only by `heldout_eval.py`. A new analysis should do the same.
- **Test offline, then break it.** The ACS pipeline, the split, the baselines, the MLP and
  every analysis have offline tests on synthetic data (`test_*.py` next to the code), and
  each safeguard was checked by breaking it on purpose and confirming a test fails. Not yet
  tested: the POI and HGI feature code (`build_poi_cache.py`, `build_hgi_graphs.py`,
  `train_hgi.py`) and three helpers (`tract_geo.py`, `check_cb_tracts.py`,
  `build_small_subset.py`). New code comes with its tests.
- **Keep docs with code.** A change to a script's behavior updates its folder's README and,
  if it changes a decision, the D-entry.
- **Dependencies** are pinned by hand in `requirements.txt`, with comments. Add a line for a
  new package; don't regenerate the file with `pip freeze`, which would drop the comments
  and pin every transitive dependency. TensorFlow stays at `2.22.0rc0`, the version every
  reported result used.
- **Folder names:** `.gitignore` excludes any directory named `models/`, `runs/`,
  `artifacts/`, `outputs/`, `checkpoints/` or `logs/`, so don't name code folders that way.
- **Pull requests** use the template in `.github/`; write "Closes #N" to close an issue.
- **AI coding agents** follow [`AGENTS.md`](AGENTS.md) and log their work in
  [`docs/ai-usage-tracker.md`](docs/ai-usage-tracker.md), for the course's AI disclosure
  requirement.

## For team members: AWS

Built data and runs are in `s3://cs-230-data/`; GPU jobs ran on EC2 in us-west-2. See
[`docs/AWS-Setup.md`](docs/AWS-Setup.md) for the setup, [`data/README.md`](data/README.md)
for downloading data, and each `run_*.sh` script for its unattended job. `src/poc/` tests
the EC2 and S3 mechanics end to end with a toy model: `export AWS_PROFILE=cs230;
src/poc/run_poc.sh` (its dataset is staged once by `src/poc/generate_upload_dataset.py`).

## Data and model sources

- ACS 2020-2024 5-year estimates and Census geography files: U.S. Census Bureau.
- MIND: [`taylor-geospatial/MIND`](https://huggingface.co/taylor-geospatial/MIND) on
  Hugging Face (MIT license).
- Overture Places, release `2026-11-18.0`: Overture Maps Foundation; check its license
  before redistributing any derived data.
- HGI: adapted from W. Huang, D. Zhang, G. Mai, X. Guo and L. Cui (2023), *Learning urban
  region representations with POIs and hierarchical graph infomax*, ISPRS Journal of
  Photogrammetry and Remote Sensing 196, 134-145
  ([doi](https://doi.org/10.1016/j.isprsjprs.2022.11.021)); reference code
  [RightBank/HGI](https://github.com/RightBank/HGI) (MIT license).

## License

The code and documentation in this repository are released under the [MIT License](LICENSE).
Data the pipeline downloads (Census files, Overture Places, MIND's weights) keeps its own
terms; see Data and model sources above.
