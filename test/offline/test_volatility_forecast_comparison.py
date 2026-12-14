#!/usr/bin/env python3
"""Explicit offline volatility forecast comparison; no trading or classifier fitting."""

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from data_process import common
from data_process.analyse.volatility_prediction_heatmap import _rogers_satchell_variance

HORIZONS = (1, 4, 16, 96)


def load_bars(path, interval_ms):
    frame = pd.read_csv(path, usecols=['open_time_ms_utc', 'open', 'high', 'low', 'close'])
    times = pd.to_datetime(frame.pop('open_time_ms_utc'), unit='ms', utc=True)
    frame.index = pd.DatetimeIndex(times, name='time').as_unit('ns')
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('Market timestamps must be unique and chronological')
    if not np.all(np.diff(frame.index.asi8) == interval_ms * 1_000_000):
        raise ValueError('Missing market bars; comparison requires continuous data')
    values = frame.to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('OHLC values must be finite and positive')
    return frame


def cumulative_targets(variance, horizon):
    """At close t, sum realized variances of bars t+1 through t+h."""
    return variance.shift(-1).rolling(horizon, min_periods=horizon).sum().shift(-(horizon - 1))


def garch_forecasts(returns, start, end, fit_days, output, logger):
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError('Install the volatility extra: uv pip install --python .venv/bin/python arch') from exc
    predictions = pd.DataFrame(np.nan, index=returns.index, columns=HORIZONS)
    anchors = returns.index[(returns.index >= start) & (returns.index < end)]
    records = []
    warm = None
    for number, (_, day) in enumerate(pd.Series(anchors, index=anchors).groupby(anchors.normalize()), 1):
        first = day.iloc[0]
        history = returns.loc[(returns.index > first - pd.Timedelta(days=fit_days)) & (returns.index <= first)].dropna() * 100
        if len(history) < 1000 or returns.index[1] > first - pd.Timedelta(days=fit_days):
            raise ValueError('Insufficient GARCH fitting history; move --start later')
        model = arch_model(history, mean='Zero', vol='GARCH', p=1, q=1, dist='t', rescale=False)
        result = model.fit(disp='off', show_warning=False, starting_values=warm,
                           options={'maxiter': 300})
        if result.convergence_flag != 0:
            result = model.fit(disp='off', show_warning=False, options={'maxiter': 1000})
        if result.convergence_flag != 0:
            candidates = []
            variance = float(history.var())
            for alpha_start, beta_start, nu_start in ((.03, .95, 8.), (.1, .85, 5.), (.05, .9, 12.)):
                initial = [variance * (1 - alpha_start - beta_start), alpha_start, beta_start, nu_start]
                candidate = model.fit(disp='off', show_warning=False, starting_values=initial,
                                      options={'maxiter': 2000, 'ftol': 1e-7})
                if candidate.convergence_flag == 0:
                    candidates.append(candidate)
            if candidates:
                result = max(candidates, key=lambda candidate: candidate.loglikelihood)
                logger.info('GARCH converged after alternate initializations at %s', first)
        if result.convergence_flag != 0:
            raise RuntimeError(f'GARCH failed to converge at {first}: {result.optimization_result.message}; no fallback forecasts are used')
        warm = result.params.to_numpy()
        omega, alpha, beta = (float(result.params[k]) for k in ('omega', 'alpha[1]', 'beta[1]'))
        persistence = alpha + beta
        state = float(result.conditional_volatility.iloc[-1]) ** 2
        for position, anchor in enumerate(day):
            value = float(returns.loc[anchor]) * 100
            if position:
                state = omega + alpha * previous_return**2 + beta * state
            next_variance = omega + alpha * value**2 + beta * state
            cumulative = 0.0
            for step in range(1, max(HORIZONS) + 1):
                cumulative += next_variance
                if step in HORIZONS:
                    predictions.loc[anchor, step] = cumulative / 10_000
                next_variance = omega + persistence * next_variance
            previous_return = value
        records.append({'refit_time': first.isoformat(), 'observations': len(history),
                        **result.params.to_dict(), 'convergence_flag': result.convergence_flag})
        pd.DataFrame(records).to_csv(output / 'garch_fits.csv', index=False)
        if number % 30 == 0 or number == 1:
            logger.info('GARCH refits=%d | date=%s | persistence=%.5f', number, first, persistence)
    pd.DataFrame(records).to_csv(output / 'garch_fits.csv', index=False)
    return predictions


def score_group(frame):
    loss = frame.qlike.to_numpy()
    n = len(frame)
    absolute = np.abs(np.sqrt(frame.forecast_variance) - np.sqrt(frame.realized_variance))
    error = frame.forecast_variance - frame.realized_variance
    row = {
        'samples': n, 'qlike_mean': loss.mean(),
        'variance_mae': np.abs(error).mean(), 'variance_rmse': np.sqrt(np.mean(error**2)),
        'volatility_mae': absolute.mean(), 'volatility_rmse': np.sqrt(np.mean(absolute**2)),
        'realized_forecast_ratio': frame.realized_variance.sum() / frame.forecast_variance.sum(),
        'underprediction_ratio': float((error < 0).mean()),
    }
    for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
        row[f'qlike_p{int(q*100)}'] = np.quantile(loss, q)
    for fraction in (0.1, 0.25):
        k = int(np.ceil(n * fraction))
        row[f'best_{int(fraction*100)}pct_qlike'] = np.sort(loss)[:k].mean()
        row[f'worst_{int(fraction*100)}pct_qlike'] = np.sort(loss)[-k:].mean()
    return row


def evaluate(frame, realized_returns, realized_rs, hybrid, ewma, garch, start, end, output):
    parts = []
    for horizon in HORIZONS:
        predicted = {'rs_hybrid': hybrid * horizon, 'return_ewma': ewma * horizon,
                     'garch_t': garch[horizon]}
        for proxy, realized in [('return_rv_15m', realized_returns), ('rs_variance', realized_rs)]:
            target = cumulative_targets(realized, horizon)
            valid = (frame.index >= start) & (frame.index < end)
            valid &= (frame.index + pd.Timedelta(minutes=15 * horizon) < end)
            valid &= np.isfinite(target) & (target >= 0)
            for values in predicted.values():
                valid &= np.isfinite(values) & (values > 0)
            if not valid.any():
                raise ValueError(f'No common valid forecasts: {proxy}, horizon={horizon}')
            high_cut = target.loc[valid].quantile(0.9)
            for model, values in predicted.items():
                actual, forecast = target.loc[valid], values.loc[valid]
                # A fixed floor handles zero realized variance consistently.
                ratio = actual.clip(lower=1e-16) / forecast.clip(lower=1e-16)
                qlike = ratio - np.log(ratio) - 1
                rows = pd.DataFrame({'time': actual.index, 'proxy': proxy, 'horizon': horizon,
                    'model': model, 'forecast_variance': forecast.to_numpy(),
                    'realized_variance': actual.to_numpy(), 'qlike': qlike.to_numpy(),
                    'high_volatility': actual.to_numpy() >= high_cut})
                # A fixed clock selects non-overlapping targets for each horizon.
                rows['nonoverlap'] = ((actual.index.asi8 // pd.Timedelta(minutes=15).value) % horizon == 0)
                rows['quarter'] = actual.index.tz_localize(None).to_period('Q').astype(str)
                parts.append(rows)
    predictions = pd.concat(parts, ignore_index=True)
    predictions.to_parquet(output / 'predictions.parquet', index=False)
    summaries = []
    for key, rows in predictions.groupby(['proxy', 'horizon', 'model']):
        for sample, subset in [('all', rows), ('nonoverlap', rows.loc[rows.nonoverlap]),
                               ('high_volatility', rows.loc[rows.high_volatility])]:
            if len(subset):
                summaries.append(dict(zip(('proxy', 'horizon', 'model'), key), sample=sample, **score_group(subset)))
    pd.DataFrame(summaries).to_csv(output / 'summary.csv', index=False)
    quarterly = []
    for key, rows in predictions.groupby(['proxy', 'horizon', 'model', 'quarter']):
        quarterly.append(dict(zip(('proxy', 'horizon', 'model', 'quarter'), key), **score_group(rows)))
    pd.DataFrame(quarterly).to_csv(output / 'quarterly.csv', index=False)
    losses = predictions.pivot(index=['proxy', 'horizon', 'time'], columns='model', values='qlike').reset_index()
    losses['garch_minus_hybrid'] = losses.garch_t - losses.rs_hybrid
    losses['garch_minus_return_ewma'] = losses.garch_t - losses.return_ewma
    losses['date'] = losses.time.dt.floor('D')
    daily = losses.groupby(['proxy', 'horizon', 'date'])[['garch_minus_hybrid', 'garch_minus_return_ewma']].mean().reset_index()
    daily.to_csv(output / 'daily_paired_losses.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prep-output-dir', type=Path, default=Path(common.DATA_OUT_DIR))
    parser.add_argument('--start', help='Inclusive forecast-origin timestamp; default: two years before Forward')
    parser.add_argument('--end', help='Exclusive target-data cutoff; default: Forward boundary')
    parser.add_argument('--fit-days', type=int, default=365)
    parser.add_argument('--save-dir', type=Path)
    args = parser.parse_args()
    if args.fit_days < 30:
        parser.error('--fit-days must be at least 30')
    preparation = common.load_pre_params_from_dir(str(args.prep_output_dir))
    if preparation.interval != '15m' or len(preparation.symbols) != 1:
        raise ValueError('This experiment requires single-asset 15-minute preparation')
    manifest = common.load_data_manifest_from_dir(str(args.prep_output_dir))
    def utc(value):
        stamp = pd.Timestamp(value)
        return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
    forward = utc(manifest['split_time'])
    end = utc(args.end) if args.end else forward
    start = utc(args.start) if args.start else end - pd.DateOffset(years=2)
    if start >= end or end > forward:
        raise ValueError('Require start < end <= Forward boundary')
    stamp = pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
    output = args.save_dir or Path(common.PERSISTENCE_DIR) / 'volatility_forecast_comparison' / stamp
    output.mkdir(parents=True, exist_ok=False)
    logger, _ = common.setup_session_logger(log_file_path=str(output / 'experiment.log'))
    paths = {'bars': common.market_data_path(preparation)}
    spec = {'preparation': json.loads((args.prep_output_dir / 'data_config_meta.json').read_text()),
            'start': start.isoformat(), 'end': end.isoformat(), 'fit_days': args.fit_days,
            'garch': {'p': 1, 'q': 1, 'mean': 'Zero', 'distribution': 'Student-t', 'refit': 'daily'},
            'horizons': list(HORIZONS), 'sources': paths, 'data_id': manifest['data_id'],
            'evaluation_bar_interval': '15m',
            'primary_target': 'Sum of future squared 15-minute close-to-close log returns',
            'secondary_target': 'Sum of future 15-minute Rogers-Satchell variances',
            'qlike': 'ratio - log(ratio) - 1; ratio=max(realized,1e-16)/max(forecast,1e-16); lower is better',
            'selection_note': 'Development comparison only; no trading and no Forward evaluation'}
    (output / 'experiment.json').write_text(json.dumps(spec, indent=2))
    logger.info('Forecast comparison | %s | origins [%s, %s)', output, start, end)
    bars = load_bars(paths['bars'], 900_000)
    bars = bars.loc[bars.index < end]
    returns = np.log(bars.close).diff()
    hybrid = common.calculate_thresholds(bars.copy(), preparation)['expected_vol'].pow(2)
    ewma = returns.pow(2).ewm(span=preparation.vol_ewma_span, adjust=False,
                             min_periods=preparation.vol_ewma_span).mean()
    garch = garch_forecasts(returns, start, end, args.fit_days, output, logger)
    evaluate(bars, returns.pow(2), _rogers_satchell_variance(bars), hybrid, ewma, garch, start, end, output)
    logger.info('Comparison complete: %s', output / 'summary.csv')


if __name__ == '__main__':
    main()
