# 2026 Paper Baseline Comparison

## Selected methods

| Paper | Venue | Mechanism relevant to segment | Official code |
|---|---|---|---|
| VPNet, “Are Global Dependencies Necessary? Scalable Time Series Forecasting via Local Cross-Variate Modeling” | ICLR 2026 | Time patches with local cross-variable convolution | [iuaku/VPNet](https://github.com/iuaku/VPNet), commit `1bca622e599c9ae8d7bf1c1cd10e471aa95ba9d0`; [OpenReview](https://openreview.net/forum?id=CNVL194fO5) |
| MixLinear, “MixLinear: Extreme Low-Resource Multivariate Time Series Forecasting with 0.1K Parameters” | ICLR 2026 | Segmented temporal extraction and low-rank spectral filtering | [aitianma/MixLinear](https://github.com/aitianma/MixLinear), commit `42dbb98a5bbe64c13bc75b3cc07a9dc4acf20106` |

VPNet models local cross-variate structure; MixLinear uses temporal segmentation and frequency-domain fusion. Their official repositories are pinned to these commits rather than reimplemented in this package.

## Excluded candidate

KDFNet, “Kalman Dynamic Filtering Network for Multivariate Time Series Forecasting” (ICASSP 2026 oral), is related to cross-variable forecasting, but the checked-in official `models/KDFNet.py` was empty at the reviewed commit `40bc14ffe5fb4dc480e1e26f35ad4265de19dd3e`. It is excluded from measured comparisons because the released core model cannot be instantiated.

## Comparison settings

The paper comparison uses seed 0 only across seven datasets and horizons 96/192/336/720, with input length 720, a chronological 70/10/20 split, train-only observed-value scaling, an 80% observed-window threshold, masked MSE loss, and validation-MSE checkpoint selection. Both official model adapters share a ten-epoch cap. VPNet uses its released ETTh1 architecture settings. MixLinear tests low-pass settings 1 and 5, then selects one by validation MSE. Reported test results use only the validation-selected setting. This is a matched protocol transfer comparison, not a claim of reproducing every paper table.

`paper_seed0.md` contains the completed 28/28 dataset/horizon report for seed 0. `paper_seed0_runs.csv` provides per-pair machine-readable scores. `paper_seed0.sha256` records the test result, checkpoint lock and checkpoint hashes for all baseline configurations. Official source repositories and their licenses remain upstream; their implementation files are not vendored here.
