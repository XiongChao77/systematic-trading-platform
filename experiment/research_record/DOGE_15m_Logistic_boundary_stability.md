# DOGEUSDT 15m logistic rolling-boundary sensitivity

## Conclusions from 2026-11-26

The current 24-month sliding pipeline is sensitive to shifts in its training schedule. The experiment changes both training-data boundaries and model replacement dates; it does not isolate data perturbation alone. Profitability is separate from training stability. No preferred replacement date is selected from these results.

| Schedule shift | CAGR for seeds 42 / 123 / 2026 | Best approximately 10% mean return | Best 25% mean return | Worst 25% mean return | Worst approximately 10% mean return |
| --- | --- | --- | --- | --- | --- |
| -14 days | -6.39% / +1.63% / -12.80% | +19.63% | +15.28% | -14.94% | -17.95% |
| -7 days | +5.50% / -20.64% / -19.56% | +23.35% | +16.26% | -21.62% | -24.12% |
| 0 days | -15.65% / -10.50% / -21.95% | +18.88% | +13.32% | -20.24% | -24.58% |
| +7 days | -14.96% / -16.57% / -7.26% | +22.17% | +15.11% | -19.11% | -24.55% |
| +14 days | -19.71% / -9.29% / -23.67% | +18.10% | +12.42% | -16.40% | -20.52% |

Tail returns use 12 common calendar-quarter segments across three seeds: 36 observations per shift. Best/worst 10% means four observations; 25% means nine. The first and last quarters are partial. Returns are not annualized, and shared market periods make these observations dependent. They are not the same segments used in the history-length experiment.

| Finding | Evidence | Interpretation |
| --- | --- | --- |
| Predictions change after boundary shifts. | Same-seed signal agreement with zero shift ranges from 81.82% to 84.78%. | About 15-18% of signals differ; aggregate agreement alone does not distinguish direction reversals from neutral/active changes. |
| Account results change substantially. | Seed-paired CAGR changes range from -10.14 to +21.15 percentage points; maximum-drawdown changes range from -19.29 to +14.70 points. | Relatively small scheduling shifts can alter trading paths materially. |
| Moving 14 days earlier helps consistently in this sample. | All three seed CAGRs improve by 9.26 / 12.13 / 9.16 points; 20/36 paired quarters improve. | This is an observed sensitivity, not evidence for selecting the earlier schedule. |
| Moving seven days earlier has mixed seed effects. | Seed 42 improves by 21.15 CAGR points; seed 123 declines by 10.14 points. | A successful single run does not demonstrate stable retraining. |

## Overall result

Two of 15 runs are profitable, but profitability is not the criterion for training stability. The saved `robustness.json` reports failure of the original requirement that at least four shift groups have positive median CAGR. That rule measures profitability consistency and is superseded as a training-stability decision rule; the original artifact remains unchanged for traceability.

The evidence does not support a claim of strong schedule robustness. A definitive data-stability assessment still requires a same-data/different-seed baseline, signal-probability and class-transition comparisons, and a design that fixes replacement dates while perturbing only historical samples. The experiment also lacks a frozen-model control, so it cannot establish whether retraining is better than keeping the original model.

## Run and evidence

Run `20261126T003502941677Z`: the same logistic model family, 95 available input features and MAE selection used in the history-length study. All groups use 24 calendar months of training, two months of validation and three-month retraining steps, with seeds 42/123/2026. Shifted OOS dates determine validation and training starts by subtracting calendar months, preserving training length. There are 165 fits and 15 continuous-account backtests.

Every backtest uses `[2023-11-10T23:45Z, 2026-07-13T23:45Z)`, the same 93,696 bars, initial equity 10,000 and a flat initial position. Forward is excluded. Different training boundaries do not imply different account evaluation boundaries here; model replacement dates do differ.

[Frozen specification](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/experiment.json) · [Every run](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/runs.csv) · [Summary](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/summary.csv) · [Seed-paired differences and signal agreement](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/paired_vs_zero.csv) · [Common-quarter paired returns](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/paired_segments_vs_zero.csv) · [Original profitability rule](../../../quant_output/sliding_boundary_comparison/20261126T003502941677Z/robustness.json)
