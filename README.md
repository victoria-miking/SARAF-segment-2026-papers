# SARAF Segment and 2026 Forecasting Baselines

This repository packages the currently selected SARAF `segment` fusion and a reproducible benchmark adapter for two closely related 2026 multivariate forecasting papers.

## Segment

The model code is in `src/unified_mapping.py`. The active configuration is `UnifiedMapping(saraf, interaction=True, candidate_k=0)`. It divides the 720-step history into 12 ordered patches, forms four receiving positions per target channel, attends over all source channels and their 12 patches, and adds a zero-initialized residual update before the original SARAF history/retrieval mappings and shared decoder. `PairComposition` is disabled in the reported segment experiments.

The implementation expects the original SARAF runtime and a trained SARAF model object. This package does not redistribute SARAF or its checkpoints. See `benchmark/newdata_runner.py` for the experiment adapter.

## 2026 Paper Comparisons

The benchmark uses released official model modules and their pinned commits:

- VPNet, “Are Global Dependencies Necessary? Scalable Time Series Forecasting via Local Cross-Variate Modeling,” ICLR 2026. Official implementation: `iuaku/VPNet`, commit `1bca622e599c9ae8d7bf1c1cd10e471aa95ba9d0`.
- MixLinear, “MixLinear: Extreme Low-Resource Multivariate Time Series Forecasting with 0.1K Parameters,” ICLR 2026. Official implementation: `aitianma/MixLinear`, commit `42dbb98a5bbe64c13bc75b3cc07a9dc4acf20106`.

The official KDFNet repository was reviewed as a candidate, but its checked-in `models/KDFNet.py` is an empty file, so no KDFNet measurements are claimed. The runnable comparison manifest records this exclusion.

## Protocol

The historical SARAF/segment comparison and seeds.csv archive three seeds. The paper comparison uses only seed 0 for all four models. The completed report contains 28/28 dataset/horizon pairs.

The expansion experiment uses seven public multivariate datasets, input length 720, horizons 96/192/336/720, chronological 70/10/20 partitions and seed 0. Statistics are fitted on observed training values only. Missing labels are masked from loss and metrics, and windows require at least 80% observed elements in both history and target ranges. Model selection uses validation MSE; the test windows are scored only after locking the selected checkpoint hash.

The 2026 baseline adapter keeps the same windows, partitions, scaler and mask. The current paper-comparison run uses seed 0 only. It trains with a common ten-epoch cap and masked MSE, then chooses the best validation-MSE epoch. VPNet uses the released ETTh1 architecture settings; MixLinear uses the released ETTh1 period and alpha settings, with its low-pass frequency parameter recorded per run. This is a controlled transfer comparison on the expanded datasets, not a claim of reproducing every paper table.

## Reproducing the experiments

The data and checkpoints are deliberately not in this repository. Place the seven prepared CSV pairs under `data/` and the official SARAF checkout under `external/SARAF/`. The papers' official code must be cloned under `external/VPNet/` and `external/MixLinear/` at the commits in `docs/paper_baselines.md`. Install PyTorch, NumPy and pandas in the selected Python environment, then use `benchmark/newdata_runner.py` for SARAF/segment and `benchmark/paper_compare.py` for VPNet/MixLinear.

The ZIP-to-CSV preparation logic is in `benchmark/prepare.py`; source archives are identified by UCI dataset IDs in the script. The prepared seven-dataset CSVs were shared between methods, with chronological 70/10/20 splits.

## Current paper results

`docs/paper_seed0.md` is the completed seed-0 test report with all 28 dataset/horizon combinations. `docs/paper_seed0_runs.csv` gives the detailed machine-readable results. The older `docs/comparison.md` and `docs/seeds.csv` contain the completed three-seed SARAF/segment results.

## Files

- `src/unified_mapping.py`: SARAF mapping wrapper and segment interaction implementation.
- `benchmark/newdata_runner.py`: SARAF versus segment runner used on expanded datasets.
- `benchmark/paper_compare.py`: runner for official VPNet and MixLinear model modules.
- `benchmark/expanded_datasets.json`: target/frequency mapping for the seven datasets.
- `docs/comparison.md`: completed SARAF/segment comparison across 84 runs.
- `docs/seeds.csv`: per-seed SARAF/segment records.
- `docs/paper_baselines.md`: baseline source, commit, settings and result status.
- `docs/paper_seed0.md`: full seed-0 report with every dataset/horizon pair, grouped improvements and mechanism analysis.
- `docs/paper_seed0_runs.csv`: machine-readable per-pair metrics, raw-target scores, selected MixLinear filter and checkpoint hashes.
- `docs/paper_seed0.sha256`: SHA-256 manifest for each 2026 baseline test record, lock file and selected checkpoint.

Raw datasets and model checkpoints are excluded. Dataset source notes, run manifests and result hashes are provided separately. This repository does not include the upstream model implementations or raw data. No license is granted for this repository at present; contact the authors before redistributing the package.
