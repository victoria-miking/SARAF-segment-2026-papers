# 2026 Paper Baseline Comparison

## Selected for Runs

| Paper | Venue | Mechanism relevant to segment | Official code commit |
|---|---|---|---|
| VPNet, “Are Global Dependencies Necessary? Scalable Time Series Forecasting via Local Cross-Variate Modeling” | ICLR 2026 | Patch representations and local cross-variable convolution | `iuaku/VPNet`, `1bca622e599c9ae8d7bf1c1cd10e471aa95ba9d0` |
| MixLinear, “MixLinear: Extreme Low-Resource Multivariate Time Series Forecasting with 0.1K Parameters” | ICLR 2026 | Segment-based temporal extraction with low-rank spectral filtering | `aitianma/MixLinear`, `42dbb98a5bbe64c13bc75b3cc07a9dc4acf20106` |

Both papers directly address mechanisms adjacent to `segment`: VPNet models local cross-variate structure; MixLinear uses segment-based temporal modeling and frequency-domain fusion. Their official repositories are pinned to the commits shown above rather than reimplemented in this package.

## Excluded Candidate

KDFNet, “Kalman Dynamic Filtering Network for Multivariate Time Series Forecasting” (ICASSP 2026 oral), is also relevant to cross-variable forecasting, but the official repository commit `40bc14ffe5fb4dc480e1e26f35ad4265de19dd3e` contains an empty `models/KDFNet.py`. It is excluded from measured comparisons because the released core model cannot be instantiated.

## Comparison Settings

Both released model modules are trained on the same seven datasets and chronological windows used for the `segment` expansion: input 720; horizons 96/192/336/720; seed 0; 70/10/20 split; train-only observed-value scaling; 80% observed-window threshold; masked MSE loss; validation-MSE checkpoint selection; test scoring after checkpoint hash lock. The 2026 adapters use a common 10-epoch cap. VPNet uses its released ETTh1 architecture settings. MixLinear uses its released ETTh1 period length and alpha, and evaluates official low-pass settings 1 and 5, selecting between them by validation MSE. This is a matched protocol transfer comparison, not a claim of reproducing every result in the papers.

The report is updated from completed test JSON files after the full queue finishes. The official source repositories and their licenses remain upstream; their implementation files are not vendored here.
