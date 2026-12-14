#!/usr/bin/env python3
"""Compare fixed training histories on a shared development OOS schedule."""

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from dataclasses import asdict, replace

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from data_process import common
from model.train import rolling_windows, train_windows
from model.train_config import DataConfig, LogisticConfig, RollingConfig, SingleModelLogistic, TrainConfig
from trade.runner.backtest_entry import main as run_backtest
from trade.runner.config import BrokerConfig, ExperimentContext, ModelDataConfig, RunnerConfig
from trade.runner.stage_accounting import slice_account
from trade.strategy.strategy_bbm import BbmStrategyConfig

MONTHS = (12, 18, 24, 30, 36)
SEEDS = (42, 123, 2026)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest():
    digest = hashlib.sha256()
    paths = [Path(__file__)]
    for directory in ('model', 'data_process', 'trade'):
        paths.extend((PROJECT_DIR / directory).rglob('*.py'))
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_DIR)).encode())
        digest.update(file_digest(path).encode())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def plan(prep_dir, seeds):
    preparation = common.load_pre_params_from_dir(str(prep_dir))
    if len(preparation.symbols) != 1:
        raise ValueError('This comparison requires single-asset prepared data')
    provenance = common.load_data_manifest_from_dir(str(prep_dir))
    frame = common.load_train_df_from_dir(str(prep_dir))
    times = pd.to_datetime(frame['open_time_date_utc'], utc=True)
    forward = pd.Timestamp(provenance['split_time'])
    interval = pd.Timedelta(milliseconds=common.get_interval_ms(preparation.interval))
    schedules = {}
    for months in MONTHS:
        windows = rolling_windows(
            times.min(), forward, forward,
            RollingConfig(mode='sliding', train_months=months,
                          validation_months=2, oos_months=3),
        )
        schedules[months] = [window for window in windows if window['phase'] == 'development']
    shared = set.intersection(*[
        {window['oos_start'] for window in windows} for windows in schedules.values()
    ])
    if not shared:
        raise ValueError('Insufficient prepared history for a shared 36-month comparison')
    for months in MONTHS:
        schedules[months] = [dict(window, fold_id=f'{index:04d}') for index, window in enumerate(
            window for window in schedules[months] if window['oos_start'] in shared
        )]
    config = copy.deepcopy(SingleModelLogistic)
    strategy = BbmStrategyConfig(fixed_hold_bars=preparation.predict_num)
    return {
        'schema_version': 1,
        'data_id': provenance['data_id'],
        'source_revision': common.git_revision(),
        'source_digest': source_digest(),
        'symbol': preparation.symbol,
        'months': list(MONTHS), 'seeds': seeds,
        'validation_months': 2, 'oos_months': 3,
        'forward_start': forward.isoformat(),
        'oos_start': schedules[36][0]['oos_start'],
        'oos_end': schedules[36][-1]['oos_end'],
        'interval_ms': int(interval.total_seconds() * 1000),
        'train_config': asdict(config),
        'strategy_config': asdict(strategy),
        'broker_config': asdict(BrokerConfig()),
        'windows': {str(months): schedules[months] for months in MONTHS},
        'selection': 'Median seed Calmar; inspect worst seed and worst OOS window',
    }


def snapshot_data(source, target):
    target.mkdir(parents=True, exist_ok=True)
    extension = 'csv' if common.CONF_DF == 'to_csv' else 'feather'
    for name in ('data_manifest.json', 'data_config_meta.json',
                 f'train_data.{extension}', f'test_data.{extension}'):
        shutil.copy2(source / name, target / name)


def restore_config(spec, seed):
    parameters = copy.deepcopy(spec['train_config'])
    parameters['model_cfg'] = LogisticConfig(**parameters['model_cfg'])
    parameters['data_cfg'] = DataConfig(**parameters['data_cfg'])
    return replace(TrainConfig(**parameters), seed=seed)


def account_slices(history, spec, windows):
    rows = []
    regions = [('window', window['fold_id'], window['oos_start'], window['oos_end'])
               for window in windows]
    start, end = pd.Timestamp(spec['oos_start']), pd.Timestamp(spec['oos_end'])
    for year in range(start.year, end.year + 1):
        left = max(start, pd.Timestamp(year=year, month=1, day=1, tz='UTC'))
        right = min(end, pd.Timestamp(year=year + 1, month=1, day=1, tz='UTC'))
        if left < right:
            regions.append(('year', str(year), left.isoformat(), right.isoformat()))
    for kind, name, left, right in regions:
        region = {'start': left, 'end': right, 'exclusive_end': True}
        result, _ = slice_account(history, [], region, spec['interval_ms'])
        if result is None:
            raise RuntimeError(f'No account history for {kind} {name}')
        performance = result['performance']
        rows.append({
            'kind': kind, 'segment': name, 'start': left, 'end': right,
            'return': performance['gross_return'],
            'pnl': performance['end_value'] - performance['start_value'],
            'max_dd_pct': result['drawdown']['max_dd_pct'],
        })
    return pd.DataFrame(rows)


def run_cell(root, spec, months, seed, logger):
    cell = root / f'{months}m' / f'seed_{seed}'
    completed = cell / 'result.json'
    if completed.exists():
        record = json.loads(completed.read_text())
        if record.get('status') != 'complete':
            raise ValueError(f'Invalid completed result: {completed}')
        logger.info('Reusing completed comparison: %sm seed=%s', months, seed)
        return record
    cell.mkdir(parents=True, exist_ok=True)
    windows = spec['windows'][str(months)]
    config = restore_config(spec, seed)
    started = time.perf_counter()
    training = train_windows(
        configs=[config], windows=windows, include_forward=False,
        prep_output_dir=str(root / 'data'), save_dir=str(cell / 'train'),
        resume=True, logger=logger,
    )
    training_seconds = time.perf_counter() - started
    backtest_dir = cell / 'backtest'
    runner = RunnerConfig(
        strategy_config=BbmStrategyConfig(**spec['strategy_config']),
        broker_config=BrokerConfig(**spec['broker_config']),
        experiment_context=ExperimentContext(git_commit=spec['source_revision']),
        save_dir=str(backtest_dir),
        data_config=ModelDataConfig(
            prep_output_dir=str(root / 'data'), train_output_dir=str(cell / 'train'),
            symbol=spec['symbol'],
        ),
    )
    started = time.perf_counter()
    result = run_backtest(logger, runner, period='long', evaluate_stages=False)
    backtest_seconds = time.perf_counter() - started
    write_json(backtest_dir / 'report.json', result['report'])
    write_json(backtest_dir / 'report_details.json', result['report_details'])
    history = pd.read_csv(backtest_dir / 'account_history.csv.gz')
    actual = pd.to_datetime(history['time'], utc=True)
    expected_end = pd.Timestamp(spec['oos_end']) - pd.Timedelta(milliseconds=spec['interval_ms'])
    if actual.iloc[0] != pd.Timestamp(spec['oos_start']) or actual.iloc[-1] != expected_end:
        raise RuntimeError('Backtest account does not span the complete common OOS period')
    slices = account_slices(history, spec, windows)
    slices.to_csv(cell / 'segments.csv', index=False)
    performance = result['report']['results']['long']
    window_slices = slices.loc[slices['kind'] == 'window']
    total_pnl = float(window_slices['pnl'].sum())
    histories = [json.loads(path.read_text()) for path in (cell / 'train').glob('*/DIRECT_3CLASS/history.json')]
    record = {
        'status': 'complete', 'months': months, 'seed': seed,
        'folds': len(windows), 'oos_start': spec['oos_start'], 'oos_end': spec['oos_end'],
        **{key: performance['performance'][key] for key in ('gross_return', 'cagr', 'calmar', 'sharpe')},
        'max_dd_pct': performance['drawdown']['max_dd_pct'],
        'trades': performance['trades']['total'],
        'profitable_window_ratio': float((window_slices['return'] > 0).mean()),
        'worst_window_return': float(window_slices['return'].min()),
        'best_window_profit_share': float(window_slices['pnl'].max() / total_pnl) if total_pnl > 0 else None,
        'training_seconds_this_attempt': training_seconds,
        'backtest_seconds': backtest_seconds,
        'executed_epochs': sum(len(history) for history in histories),
        'epoch_cap_ratio': sum(len(history) == config.epochs for history in histories) / len(histories),
        'macro_f1': training['oos_metrics'][config.train_task]['macro_f1'],
        'model_metrics': training['oos_metrics'],
    }
    write_json(completed, record)
    (cell / 'error.json').unlink(missing_ok=True)
    return record


def summarize(root, spec):
    records = [json.loads(path.read_text()) for path in root.glob('*m/seed_*/result.json')]
    if not records:
        return
    table = pd.DataFrame(records).drop(columns=['model_metrics'])
    table.to_csv(root / 'runs.csv', index=False)
    summary = table.groupby('months').agg(
        completed_seeds=('seed', 'count'),
        calmar_median=('calmar', 'median'), calmar_min=('calmar', 'min'), calmar_max=('calmar', 'max'),
        cagr_median=('cagr', 'median'), cagr_min=('cagr', 'min'),
        max_dd_pct_worst=('max_dd_pct', 'max'), sharpe_median=('sharpe', 'median'),
        macro_f1_median=('macro_f1', 'median'),
        profitable_window_ratio_median=('profitable_window_ratio', 'median'),
        worst_window_return=('worst_window_return', 'min'),
    ).reset_index()
    summary['all_seeds_complete'] = summary['completed_seeds'].eq(len(spec['seeds']))
    summary.to_csv(root / 'summary.csv', index=False)
    segments = []
    for path in root.glob('*m/seed_*/segments.csv'):
        if not (path.parent / 'result.json').exists():
            continue
        part = pd.read_csv(path)
        part['months'] = int(path.parent.parent.name[:-1])
        part['seed'] = int(path.parent.name.split('_')[1])
        segments.append(part)
    if segments:
        pd.concat(segments, ignore_index=True).to_csv(root / 'segments.csv', index=False)
    baseline = table.loc[table.months.eq(12), ['seed', 'cagr', 'calmar']]
    paired = table.merge(baseline, on='seed', suffixes=('', '_12m'))
    paired['cagr_difference_vs_12m'] = paired.cagr - paired.cagr_12m
    paired['calmar_difference_vs_12m'] = paired.calmar - paired.calmar_12m
    paired[['months', 'seed', 'cagr_difference_vs_12m', 'calmar_difference_vs_12m']].to_csv(
        root / 'paired_vs_12m.csv', index=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prep-output-dir', type=Path, default=Path(common.DATA_OUT_DIR))
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--resume', type=Path, help='Existing experiment directory to continue')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--plan-only', action='store_true', help='Freeze data and windows without training')
    args = parser.parse_args()
    if args.resume and args.save_dir:
        parser.error('--resume and --save-dir cannot be combined')
    if len(args.seeds) != len(set(args.seeds)):
        parser.error('--seeds must be unique')
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error('--seeds must be integers from 0 to 2**32 - 1')
    if args.resume:
        root = args.resume.resolve()
        spec = json.loads((root / 'experiment.json').read_text())
        if common.git_revision() != spec['source_revision']:
            raise ValueError('Source revision changed; start a new experiment')
        if source_digest() != spec['source_digest']:
            raise ValueError('Experiment source files changed; start a new experiment')
        if '--seeds' in sys.argv and args.seeds != spec['seeds']:
            parser.error('Resume uses the seeds frozen in experiment.json')
    else:
        stamp = pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
        root = (args.save_dir or Path(common.PERSISTENCE_DIR) / 'sliding_history_comparison' / stamp).resolve()
        root.mkdir(parents=True, exist_ok=False)
        spec = plan(args.prep_output_dir.resolve(), args.seeds)
        snapshot_data(args.prep_output_dir.resolve(), root / 'data')
        spec['data_files'] = {path.name: file_digest(path) for path in (root / 'data').iterdir()}
        write_json(root / 'experiment.json', spec)
    if common.load_data_manifest_from_dir(str(root / 'data'))['data_id'] != spec['data_id']:
        raise ValueError('Frozen preparation data_id changed')
    for name, digest in spec['data_files'].items():
        if file_digest(root / 'data' / name) != digest:
            raise ValueError(f'Frozen prepared file changed: {name}')
    logger, _ = common.setup_session_logger(log_file_path=str(root / 'experiment.log'), file_level=logging.INFO)
    count = len(spec['windows']['36'])
    logger.info('Experiment: %s | lengths=%s | seeds=%s | windows=%s | total fits=%s',
                root, spec['months'], spec['seeds'], count, count * len(spec['months']) * len(spec['seeds']))
    logger.info('Common OOS: [%s, %s); Forward is excluded', spec['oos_start'], spec['oos_end'])
    logger.info('Resume with: python experiment/sliding_history_comparison.py --resume %s', root)
    if args.plan_only:
        return
    for seed in spec['seeds']:
        for months in spec['months']:
            try:
                run_cell(root, spec, months, seed, logger)
            except Exception as exc:
                write_json(root / f'{months}m' / f'seed_{seed}' / 'error.json', {'error': str(exc)})
                logger.exception('Comparison failed: %sm seed=%s; resume the same experiment to continue', months, seed)
                raise
            finally:
                summarize(root, spec)
    logger.info('Comparison complete: %s', root / 'summary.csv')


if __name__ == '__main__':
    main()
