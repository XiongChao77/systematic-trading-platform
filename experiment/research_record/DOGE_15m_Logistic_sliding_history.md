# DOGEUSDT 15m logistic sliding-history comparison

## Conclusions from 2026-11-26

No training-history length is established as the preferred choice. Short histories have stronger upper-tail window returns; 36 months reduces downside-tail losses. Thirty months produces similar full-period returns across seeds, but all three returns are negative. These conclusions apply to the frozen logistic configuration, not the earlier XGBoost Trigger/Direction experiments.

| Training months | CAGR for seeds 42 / 123 / 2026 | Mean return of best 4 windows | Mean return of best 9 windows | Mean return of worst 9 windows | Mean return of worst 4 windows |
| --- | --- | --- | --- | --- | --- |
| 12 | -0.52% / -12.58% / -23.64% | +20.25% | +14.66% | -17.68% | -21.91% |
| 18 | -20.48% / -12.51% / -3.34% | +19.28% | +15.14% | -17.49% | -20.53% |
| 24 | -17.76% / -11.20% / -21.72% | +17.77% | +11.90% | -18.40% | -25.07% |
| 30 | -11.76% / -8.83% / -10.51% | +17.08% | +12.96% | -18.94% | -23.42% |
| 36 | -4.13% / -15.81% / +1.32% | +17.07% | +12.26% | -14.86% | -19.25% |

Tail statistics pool 11 three-month OOS windows across three seeds, giving 33 observations per history length. Four observations approximate the best/worst 10%; nine approximate 25%. Window returns are not annualized. Repeated seeds share market periods and are not independent samples. These tails describe outcomes selected after evaluation, not opportunities identified in advance.

| Comparison | Conclusion | Evidence |
| --- | --- | --- |
| 36 versus 12 months | The better aggregate result is not a consistent seed-paired improvement. | CAGR improves for only one of three seeds; differences for seeds 42 / 123 / 2026 are -3.61 / -3.23 / +24.96 percentage points. |
| 30 versus 24 months | Thirty months improves all three seed-paired CAGRs, without producing profitability. | Improvements are +6.00 / +2.37 / +11.21 percentage points; 19 of 33 paired windows improve. |
| Seed sensitivity | Thirty months is the most consistent full-period result, but consistency is not profitability. | Its seed CAGR standard deviation is 1.47 percentage points, versus 8.75 for 36 months. Three seeds provide limited evidence. |
| Temporal concentration | The only profitable run does not establish a reliable advantage. | The 36-month, seed-2026 run returns +3.68% overall with 29.88% maximum drawdown. Its best window earns about 2,285 against about 368 total net profit. |
| Training budget | Increasing the 100-epoch cap is not supported by this experiment. | All 165 fits execute 9-25 epochs; none reaches the cap. |

## Overall result

Fourteen of 15 complete backtests lose money. Different seeds rank 12, 30 and 36 months first. Retain 12/18 months as upper-tail research candidates and 36 months as a downside-tail candidate; do not select a winning seed or declare a universally optimal history. The experiment does not compare retraining against a frozen model and cannot establish that rolling training is better or worse than no retraining.

Reports also contain unexplained meltdown events whose causes have not been resolved. Transaction costs turn many positive average gross trade outcomes negative. These are limitations, not proven explanations for the differences between history lengths.

## Run and evidence

Run `20261125T145917622647Z`: DOGEUSDT 15m, PyTorch single-head logistic three-class model, sequence length 32, stride 2, all 95 available input features, MAE checkpoint selection, maximum 100 epochs and patience 8. Sliding histories are 12/18/24/30/36 calendar months, followed by two months of validation and three months of OOS. Seeds are 42/123/2026. All groups share 11 OOS windows over `[2023-10-27T23:45Z, 2026-07-27T23:45Z)`, 96,384 account bars, initial equity 10,000 and continuous account execution. Forward is excluded. Later feature-list changes are outside this experiment.

[Frozen specification](../../../quant_output/sliding_history_comparison/20261125T145917622647Z/experiment.json) · [Every run](../../../quant_output/sliding_history_comparison/20261125T145917622647Z/runs.csv) · [Summary](../../../quant_output/sliding_history_comparison/20261125T145917622647Z/summary.csv) · [Window and annual returns](../../../quant_output/sliding_history_comparison/20261125T145917622647Z/segments.csv) · [Seed-paired differences](../../../quant_output/sliding_history_comparison/20261125T145917622647Z/paired_vs_12m.csv)
