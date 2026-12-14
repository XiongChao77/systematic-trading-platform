# DOGEUSDT 15m volatility forecast comparison

## Conclusions from 2026-11-26

GARCH(1,1) with Student-t innovations improves short-horizon forecast losses under the tested configuration. It does not dominate at 24 hours. Keep the trading pipeline unchanged until a separate trading experiment is performed. The primary comparison uses only 15-minute candles, as requested; the earlier one-minute realized-variance comparison is an auxiliary study, not the primary decision basis.

| Forecast horizon | Current RS Hybrid mean QLIKE | Return EWMA mean QLIKE | GARCH mean QLIKE | GARCH loss reduction versus Hybrid |
| --- | --- | --- | --- | --- |
| 1 bar / 15 minutes | 1.9219 | 1.8147 | 1.7037 | 11.35% |
| 4 bars / 1 hour | 0.7976 | 0.7031 | 0.6240 | 21.76% |
| 16 bars / 4 hours | 0.5174 | 0.4507 | 0.4188 | 19.06% |
| 96 bars / 24 hours | 0.3267 | 0.3106 | 0.3502 | -7.19% |

QLIKE is a variance-forecast loss; lower is better. The primary target is the sum of future squared 15-minute close-to-close log returns. It is a noisy proxy for latent realized variance, particularly at one bar. Future 15-minute Rogers-Satchell variance sums provide a secondary sensitivity check, and are not interchangeable with the primary target.

| Finding | Conclusion | Evidence |
| --- | --- | --- |
| Temporal consistency | Short-horizon improvement is more consistent than daily-horizon improvement. | GARCH beats Hybrid in 9/9 quarter segments at 15 minutes and 1 hour, 7/9 at 4 hours, and 3/9 at 24 hours. First and last quarters are partial. |
| 24-hour average accuracy | Return EWMA leads this tested group. | Mean QLIKE is 0.3106 versus 0.3267 Hybrid and 0.3502 GARCH. |
| 24-hour extreme errors | GARCH reduces large losses despite worse average accuracy. | Mean worst-10% QLIKE is 1.3531 versus 1.7553 Hybrid; worst-25% is 0.9073 versus 1.0003. |
| 24-hour favorable cases | Hybrid fits its easiest cases more closely. | Mean best-10% QLIKE is 0.0012 versus 0.0031 GARCH; best-25% is 0.0076 versus 0.0173. These sets are ranked separately per model. |
| Calibration | GARCH and Hybrid overpredict aggregate 24-hour squared-return variation. | Realized/forecast variance ratios are 0.6548 and 0.6630, compared with 0.9986 for return EWMA. This does not imply conditional calibration in every volatility regime. |

## Evaluation protocol

- Current Hybrid is the square root of an equal-weight mixture of RS-variance EWMA(span 192) and SMA(window 2688). Its saved `expected_vol` is a one-bar scale. For horizon H, its variance forecast is H times current one-bar variance.
- Return EWMA uses squared 15-minute log returns, span 192 and the same H-times-current-variance horizon extrapolation. It helps distinguish the input-measure difference from the GARCH dynamics difference.
- GARCH fixes p=q=1, zero conditional mean and Student-t innovations. Omega, alpha, beta and Student-t degrees of freedom are fitted from the preceding 365 days once daily. Within each day parameters are fixed and conditional variance is updated as returns arrive. Multi-step conditional variances are summed. No GARCH specification search was performed.
- At candle close t, inputs include data only through t; the target uses t+1 through t+H. Targets reaching beyond the exclusive evaluation cutoff are excluded. All three models share the same valid timestamps within each horizon and target proxy.
- QLIKE is `ratio - log(ratio) - 1`, with `ratio = max(realized_variance, 1e-16) / max(forecast_variance, 1e-16)`. Results include MAE/RMSE, calibration, loss quantiles, best/worst 10% and 25%, high-volatility subsets, quarter summaries, daily paired losses and fixed-clock non-overlapping forecasts. Tail means use separately ranked observations, not paired tail membership.
- Seven hundred thirty-one GARCH fits converged. Failed initial fits were retried with alternative initializations; no replacement-model predictions were substituted. Analytic forecasts were checked against the library; a future-return perturbation check preserved earlier predictions, and cumulative targets were checked against explicit future-return sums.

## Overall result and limits

The result supports further investigation of GARCH for 15-minute to 4-hour forecasts, not an unconditional replacement of Hybrid. The primary 24-hour result illustrates the tradeoff between average accuracy and extreme-error protection. Prediction accuracy has not been tested as a trading advantage, and no classifier, label scheme or trading threshold was changed by this study.

This is a development-period comparison, not an untouched final test. Horizon forecasts overlap; daily paired losses and non-overlapping subsets are provided, but no dependence-adjusted significance claim has been established. Only one GARCH family, fitting-history length and refit schedule were tested.

## Run and evidence

Primary run `20261126T152741688666Z` evaluates `[2024-07-27T23:45Z, 2026-07-27T23:45Z)`, excluding Forward. There are 70,079 / 70,076 / 70,064 / 69,984 shared forecast origins for horizons 1 / 4 / 16 / 96. Both training inputs and realized-variance proxies use 15-minute candles. The `arch` package was used for GARCH estimation.

[Specification](../../../quant_output/volatility_forecast_comparison/20261126T152741688666Z/experiment.json) · [All metrics, subsets and tails](../../../quant_output/volatility_forecast_comparison/20261126T152741688666Z/summary.csv) · [Quarter metrics](../../../quant_output/volatility_forecast_comparison/20261126T152741688666Z/quarterly.csv) · [Daily paired loss differences](../../../quant_output/volatility_forecast_comparison/20261126T152741688666Z/daily_paired_losses.csv) · [Daily fitted parameters](../../../quant_output/volatility_forecast_comparison/20261126T152741688666Z/garch_fits.csv)

The earlier auxiliary run `20261126T152326937603Z` used 15-minute predictors but one-minute squared returns for its primary realized-variance proxy. Its 24-hour ranking differs and must not be substituted for the primary 15-minute result. [Auxiliary specification](../../../quant_output/volatility_forecast_comparison/20261126T152326937603Z/experiment.json) · [Auxiliary metrics](../../../quant_output/volatility_forecast_comparison/20261126T152326937603Z/summary.csv)
