#!/usr/bin/env python3
"""Measure sliding-window sensitivity to small retraining-date shifts."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from data_process import common
from experiment import sliding_history_comparison as shared
from model.train import train_windows, validate_windows
from trade.runner.backtest_entry import main as run_backtest
from trade.runner.config import BrokerConfig, ExperimentContext, ModelDataConfig, RunnerConfig
from trade.strategy.strategy_bbm import BbmStrategyConfig

OFFSETS = (-14, -7, 0, 7, 14)


def source_digest():
    return hashlib.sha256((shared.source_digest() + shared.file_digest(__file__)).encode()).hexdigest()


def offset_tag(days):
    return f'offset_{days:+d}d'


def plan(prep_dir, seeds):
    spec = shared.plan(prep_dir, seeds)
    baseline = spec['windows']['24']
    forward = pd.Timestamp(spec['forward_start'])
    schedules = {}
    for days in OFFSETS:
        windows = []
        shift = pd.Timedelta(days=days)
        for row in baseline:
            oos_start = pd.Timestamp(row['oos_start']) + shift
            validation = oos_start - pd.DateOffset(months=2)
            windows.append({
                'fold_id': row['fold_id'], 'phase': 'development',
                'train_start': (validation - pd.DateOffset(months=24)).isoformat(),
                'validation_start': validation.isoformat(),
                'oos_start': oos_start.isoformat(),
                'oos_end': min(pd.Timestamp(row['oos_end']) + shift, forward).isoformat(),
            })
        schedules[str(days)] = validate_windows(windows, forward)
    first = max(pd.Timestamp(rows[0]['oos_start']) for rows in schedules.values())
    last = min(pd.Timestamp(rows[-1]['oos_end']) for rows in schedules.values())
    if first >= last:
        raise ValueError('Shifted schedules have no common OOS period')
    frame = common.load_train_df_from_dir(str(prep_dir))
    earliest = pd.to_datetime(frame['open_time_date_utc'], utc=True).min()
    if any(pd.Timestamp(rows[0]['train_start']) < earliest for rows in schedules.values()):
        raise ValueError('Insufficient training history for negative date shifts')
    spec.pop('months')
    spec.update(
        experiment_type='sliding_boundary_comparison', train_months=24,
        offsets_days=list(OFFSETS), windows=schedules,
        baseline_oos_start=baseline[0]['oos_start'], baseline_oos_end=baseline[-1]['oos_end'],
        oos_start=first.isoformat(), oos_end=last.isoformat(), source_digest=source_digest(),
        selection='Boundary robustness audit; do not select the best offset',
        success_rule={'minimum_positive_offset_groups': 4, 'group_metric': 'median seed CAGR > 0'},
    )
    return spec


def common_segments(spec):
    start, end = pd.Timestamp(spec['oos_start']), pd.Timestamp(spec['oos_end'])
    cursor = pd.Timestamp(year=start.year, month=((start.month - 1) // 3) * 3 + 1, day=1, tz='UTC')
    windows = []
    while cursor < end:
        right = cursor + pd.DateOffset(months=3)
        windows.append({
            'fold_id': f'{cursor.year}Q{(cursor.month - 1) // 3 + 1}',
            'oos_start': max(start, cursor).isoformat(),
            'oos_end': min(end, right).isoformat(),
        })
        cursor = right
    return windows


def run_cell(root, spec, offset, seed, logger):
    cell = root / offset_tag(offset) / f'seed_{seed}'
    completed = cell / 'result.json'
    if completed.exists():
        record = json.loads(completed.read_text())
        if record.get('status') != 'complete':
            raise ValueError(f'Invalid completed result: {completed}')
        if not (cell / 'signals.pkl').is_file():
            raise FileNotFoundError(f'Missing signals for completed run: {cell}')
        logger.info('Reusing completed boundary run: offset=%s seed=%s', offset, seed)
        return record
    cell.mkdir(parents=True, exist_ok=True)
    config = shared.restore_config(spec, seed)
    started = time.perf_counter()
    train_windows(
        configs=[config], windows=spec['windows'][str(offset)], include_forward=False,
        prep_output_dir=str(root / 'data'), save_dir=str(cell / 'train'),
        resume=True, logger=logger,
    )
    training_seconds = time.perf_counter() - started
    runner = RunnerConfig(
        strategy_config=BbmStrategyConfig(**spec['strategy_config']),
        broker_config=BrokerConfig(**spec['broker_config']),
        experiment_context=ExperimentContext(git_commit=spec['source_revision']),
        save_dir=str(cell / 'backtest'),
        data_config=ModelDataConfig(
            prep_output_dir=str(root / 'data'), train_output_dir=str(cell / 'train'),
            symbol=spec['symbol'], backtest_start=spec['oos_start'], backtest_end=spec['oos_end'],
        ),
    )
    started = time.perf_counter()
    result = run_backtest(logger, runner, period='long', evaluate_stages=False)
    backtest_seconds = time.perf_counter() - started
    shared.write_json(cell / 'backtest' / 'report.json', result['report'])
    shared.write_json(cell / 'backtest' / 'report_details.json', result['report_details'])
    history = pd.read_csv(cell / 'backtest' / 'account_history.csv.gz')
    times = pd.to_datetime(history['time'], utc=True)
    interval = pd.Timedelta(milliseconds=spec['interval_ms'])
    if times.iloc[0] != pd.Timestamp(spec['oos_start']) or times.iloc[-1] + interval != pd.Timestamp(spec['oos_end']):
        raise RuntimeError('Account does not span the full common OOS interval')
    if history['previous_position'].iloc[0] != 0:
        raise RuntimeError('Common-period backtest must start flat')
    if abs(history['previous_equity'].iloc[0] - spec['broker_config']['initial_equity']) > 1e-6:
        raise RuntimeError('Common-period backtest initial equity differs')
    segments = shared.account_slices(history, spec, common_segments(spec))
    segments['kind'] = segments['kind'].replace({'window': 'quarter'})
    segments.to_csv(cell / 'segments.csv', index=False)
    signals = pd.read_pickle(cell / 'train' / 'oos_predictions.pkl')
    signal_times = pd.to_datetime(signals['open_time_date_utc'], utc=True)
    signals = signals.loc[(signal_times >= pd.Timestamp(spec['oos_start'])) &
                          (signal_times < pd.Timestamp(spec['oos_end']))].copy()
    signals['open_time_date_utc'] = pd.to_datetime(signals['open_time_date_utc'], utc=True)
    if len(signals) != len(history) or signals['open_time_date_utc'].duplicated().any():
        raise RuntimeError('Signals must cover every common-period bar exactly once')
    if not signals['prediction_scope'].eq('oos').all():
        raise RuntimeError('Boundary comparison accepts only OOS predictions')
    signals[['open_time_date_utc', 'pred']].to_pickle(cell / 'signals.pkl')
    performance = result['report']['results']['long']
    quarterly = segments.loc[segments.kind.eq('quarter')]
    pnl = float(quarterly.pnl.sum())
    record = {
        'status': 'complete', 'offset_days': offset, 'seed': seed, 'train_months': 24,
        'folds': len(spec['windows'][str(offset)]),
        'oos_start': spec['oos_start'], 'oos_end': spec['oos_end'],
        **{key: performance['performance'][key] for key in ('gross_return', 'cagr', 'calmar', 'sharpe')},
        'max_dd_pct': performance['drawdown']['max_dd_pct'], 'trades': performance['trades']['total'],
        'profitable_quarter_ratio': float((quarterly['return'] > 0).mean()),
        'worst_quarter_return': float(quarterly['return'].min()),
        'best_quarter_profit_share': float(quarterly.pnl.max() / pnl) if pnl > 0 else None,
        'training_seconds_this_attempt': training_seconds, 'backtest_seconds': backtest_seconds,
        'model_metrics': performance['model_metrics'],
    }
    shared.write_json(completed, record)
    (cell / 'error.json').unlink(missing_ok=True)
    return record


def summarize(root, spec):
    paths = sorted(root.glob('offset_*d/seed_*/result.json'))
    if not paths:
        return
    records = [json.loads(path.read_text()) for path in paths]
    table = pd.DataFrame(records).drop(columns=['model_metrics'])
    table.to_csv(root / 'runs.csv', index=False)
    summary = table.groupby('offset_days').agg(
        completed_seeds=('seed', 'count'), cagr_median=('cagr', 'median'), cagr_min=('cagr', 'min'),
        calmar_median=('calmar', 'median'), calmar_min=('calmar', 'min'), calmar_max=('calmar', 'max'),
        max_dd_pct_worst=('max_dd_pct', 'max'), sharpe_median=('sharpe', 'median'),
        worst_quarter_return=('worst_quarter_return', 'min'),
    ).reset_index()
    summary['all_seeds_complete'] = summary.completed_seeds.eq(len(spec['seeds']))
    summary.to_csv(root / 'summary.csv', index=False)
    paired = []
    segment_parts = []
    for path, record in zip(paths, records):
        segments = pd.read_csv(path.parent / 'segments.csv')
        segments['offset_days'], segments['seed'] = record['offset_days'], record['seed']
        segment_parts.append(segments)
        baseline = root / offset_tag(0) / f'seed_{record["seed"]}'
        if not (baseline / 'result.json').is_file():
            continue
        reference = json.loads((baseline / 'result.json').read_text())
        signals = pd.read_pickle(path.parent / 'signals.pkl').set_index('open_time_date_utc')['pred']
        reference_signals = pd.read_pickle(baseline / 'signals.pkl').set_index('open_time_date_utc')['pred']
        if not signals.index.equals(reference_signals.index):
            raise RuntimeError('Paired signals have different timestamps')
        paired.append({
            'offset_days': record['offset_days'], 'seed': record['seed'],
            'cagr_difference_vs_zero': record['cagr'] - reference['cagr'],
            'calmar_difference_vs_zero': record['calmar'] - reference['calmar'],
            'max_dd_pct_difference_vs_zero': record['max_dd_pct'] - reference['max_dd_pct'],
            'signal_agreement': float(signals.eq(reference_signals).mean()),
            'signal_rows': len(signals),
        })
    pd.DataFrame(paired).to_csv(root / 'paired_vs_zero.csv', index=False)
    segments = pd.concat(segment_parts, ignore_index=True)
    segments.to_csv(root / 'segments.csv', index=False)
    reference = segments.loc[segments.offset_days.eq(0), ['seed', 'kind', 'segment', 'return']]
    comparison = segments.merge(reference, on=['seed', 'kind', 'segment'], suffixes=('', '_zero'))
    comparison['return_difference_vs_zero'] = comparison['return'] - comparison.return_zero
    comparison.to_csv(root / 'paired_segments_vs_zero.csv', index=False)
    complete = len(summary) == len(spec['offsets_days']) and bool(summary.all_seeds_complete.all())
    positive = int(summary.cagr_median.gt(0).sum())
    shared.write_json(root / 'robustness.json', {
        'complete': complete, 'positive_offset_groups': positive,
        'required_positive_offset_groups': spec['success_rule']['minimum_positive_offset_groups'],
        'positive_group_rule_passed': positive >= spec['success_rule']['minimum_positive_offset_groups'] if complete else None,
        'interpretation': 'A positive-group pass supports profitability consistency only; inspect drawdowns and worst cases separately.',
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prep-output-dir', type=Path, default=Path(common.DATA_OUT_DIR))
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(shared.SEEDS))
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.resume and args.save_dir:
        parser.error('--resume and --save-dir cannot be combined')
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error('Seeds must be unique integers from 0 to 2**32 - 1')
    if args.resume:
        root = args.resume.resolve()
        spec = json.loads((root / 'experiment.json').read_text())
        if spec.get('experiment_type') != 'sliding_boundary_comparison':
            raise ValueError('Resume requires a boundary comparison experiment')
        if spec['source_revision'] != common.git_revision() or spec['source_digest'] != source_digest():
            raise ValueError('Experiment source changed; start a new experiment')
        if '--seeds' in sys.argv and args.seeds != spec['seeds']:
            parser.error('Resume uses frozen experiment seeds')
    else:
        spec = plan(args.prep_output_dir.resolve(), args.seeds)
        stamp = pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
        root = (args.save_dir or Path(common.PERSISTENCE_DIR) / 'sliding_boundary_comparison' / stamp).resolve()
        root.mkdir(parents=True, exist_ok=False)
        shared.snapshot_data(args.prep_output_dir.resolve(), root / 'data')
        spec['data_files'] = {path.name: shared.file_digest(path) for path in (root / 'data').iterdir()}
        shared.write_json(root / 'experiment.json', spec)
    for name, digest in spec['data_files'].items():
        if shared.file_digest(root / 'data' / name) != digest:
            raise ValueError(f'Frozen prepared file changed: {name}')
    logger, _ = common.setup_session_logger(log_file_path=str(root / 'experiment.log'), file_level=logging.INFO)
    fits = sum(len(rows) for rows in spec['windows'].values()) * len(spec['seeds'])
    logger.info('Boundary experiment: %s | train=24 months | offsets=%s | seeds=%s | fits=%s',
                root, spec['offsets_days'], spec['seeds'], fits)
    logger.info('Common OOS: [%s, %s); Forward excluded', spec['oos_start'], spec['oos_end'])
    logger.info('Resume: python experiment/sliding_boundary_comparison.py --resume %s', root)
    if args.plan_only:
        return
    for seed in spec['seeds']:
        for offset in [0] + [days for days in spec['offsets_days'] if days != 0]:
            try:
                run_cell(root, spec, offset, seed, logger)
            except Exception as exc:
                shared.write_json(root / offset_tag(offset) / f'seed_{seed}' / 'error.json', {'error': str(exc)})
                logger.exception('Boundary comparison failed; resume the same experiment to continue')
                raise
            finally:
                summarize(root, spec)
    logger.info('Boundary comparison complete: %s', root / 'summary.csv')


if __name__ == '__main__':
    main()
