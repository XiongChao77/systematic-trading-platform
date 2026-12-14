import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
from data_process import common
from trade.runner.backtest_entry import main
from trade.runner.analyze_backtest_report import plot_equity_curves
from trade.runner.config import BrokerConfig, ExperimentContext, ModelDataConfig, RunnerConfig
from trade.strategy.strategy_bbm import BbmStrategyConfig

parser = argparse.ArgumentParser(description="Backtest the completed run in output/train/default.")
parser.add_argument("--symbol", help="Target symbol when training used multiple assets")
args = parser.parse_args()
model_dir = os.path.join(common.TRAIN_OUT_DIR, "default")
with open(os.path.join(model_dir, "rolling_manifest.json"), encoding="utf-8") as handle:
    training_manifest = json.load(handle)
if training_manifest.get("status") != "complete":
    raise ValueError("Default training run is not complete")
preparation = common.load_pre_params_from_dir(model_dir)
if args.symbol and args.symbol not in preparation.symbols:
    parser.error("--symbol must be one of: " + ", ".join(preparation.symbols))
if not args.symbol and len(preparation.symbols) != 1:
    parser.error("Multiasset training requires --symbol: " + ", ".join(preparation.symbols))
target_symbol = args.symbol or preparation.symbol
backtest_root = os.path.join(common.PERSISTENCE_DIR, "simulation", f"{target_symbol}_{preparation.interval}")
started_at = datetime.now(timezone.utc)
backtest_dir = os.path.join(
    backtest_root, started_at.strftime("%Y-%m-%d"), started_at.strftime("%H_%M_%S_%fZ"),
)
os.makedirs(backtest_dir, exist_ok=False)

config = RunnerConfig(
    strategy_config=BbmStrategyConfig(
        fixed_hold_bars=preparation.predict_num,
    ),
    broker_config=BrokerConfig(),
    save_dir=backtest_dir,
    experiment_context=ExperimentContext(git_commit=common.git_revision()),
    data_config=ModelDataConfig(
        prep_output_dir=training_manifest["prep_output_dir"],
        train_output_dir=model_dir,
        device="auto",
        symbol=target_symbol,
    ),
)

log_dir = os.path.abspath(config.save_dir)
os.makedirs(log_dir, exist_ok=True)
logger, log_path = common.setup_session_logger(
    log_file_path=os.path.join(log_dir, "experiment.log"),
    console_level=logging.INFO,
    file_level=logging.INFO,
)

try:
    logger.info("Using completed training run: %s", model_dir)
    result = main(
        logger,
        config,
        period="long",
        evaluate_stages=False,
    )
    for name, payload in (
        ("report.json", result["report"]),
        ("report_details.json", result["report_details"]),
        ("training_manifest.json", training_manifest),
    ):
        with open(os.path.join(log_dir, name), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    equity_path = plot_equity_curves(
        result,
        log_dir,
        file_name="equity_curve.png",
        normalize_equity=False,
        include_oos=False,
        logger=logger,
    )
    if equity_path is None:
        raise RuntimeError("Backtest returned no equity curve to plot")
    logger.info("Equity curve saved to: %s", os.path.abspath(equity_path))
except Exception:
    logger.exception("Backtest failed")
    raise
finally:
    logger.info("Backtest log file: %s", log_path)
