# Research records

Keep research decisions and their evidence in Git. Keep model checkpoints, raw reports, account histories and figures in `quant_output`; link them from the record instead of copying them into this directory.

| Record | Status | Current decision |
| --- | --- | --- |
| [DOGEUSDT 15m Trigger/Direction research](DOGE_15m_TBM.md) | Development selection; Forward untested | Stop 0.618; hold 96; explore depths 4/5/6; raise the 100-round cap for learning rate 0.01; no clear child-weight preference |
| [DOGEUSDT 15m logistic sliding histories](DOGE_15m_Logistic_sliding_history.md) | Development OOS comparison; no optimal length established | Short histories have stronger upper tails; 36 months reduces downside tails; 30 months has consistent but negative seed returns |
| [DOGEUSDT 15m logistic boundary sensitivity](DOGE_15m_Logistic_boundary_stability.md) | Schedule sensitivity observed; pure data stability not isolated | Separate data perturbation from replacement timing and seed variation; profitability is not a training-stability pass criterion |
| [DOGEUSDT 15m volatility forecasts](DOGE_15m_volatility_forecasts.md) | Forecast-only development comparison; trading untested | GARCH improves 15-minute to 4-hour losses; return EWMA leads 24-hour mean QLIKE; GARCH reduces extreme 24-hour errors |

Lead each dated entry with the decision and the conclusion for each tested parameter. Include only the figures needed to support those conclusions. Link to the full results, configuration and evaluation period so readers can verify them. Hypotheses are optional. Mark superseded conclusions when updating the record and keep the index in sync with the current decision. [Template](template.md)
