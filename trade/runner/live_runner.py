#!/usr/bin/env python3
"""Multi-strategy live runner with shared market-data feeds.

Pipeline:

    shared data feed -> serial feature generation and model inference
    -> bounded account queues -> strategy intent -> configured live venue

Each strategy is restored from a shared canonical JSONL backtest report and
selected by its live-config hash.  Live-only settings choose the model artifact,
inference device, and execution venue; strategy and market parameters remain
owned by the report.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import ntpath
import os, sys
import queue
import select
import time
from numbers import Real
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, ClassVar, Iterable, Mapping, Optional
from enum import Enum, auto
import pandas as pd
import threading

current_work_dir = os.path.dirname(__file__)
sys.path.append(os.path.join(current_work_dir, "..", ".."))
from data_process import common
from data_process.utils import config_from_dict_train
from model.model_loader import ModelHandler
from trade.feed.feed_base import DataFeedBase
from trade.core.protocol import (
    ActionType,
    AccountView,
    Firm,
    MarketView,
    Observation,
    PositionDir,
    Signal,
    TradeIntent,
)
from trade.core.execution import ExecutionEvent, ExecutionReport
from trade.runner.connection_state import pipeline_can_trade, pipeline_connection
from trade.runner.account_execution import AccountExecution
from trade.runner.idle_scheduler import IdleScheduler
from trade.runner.stage_timing import StageTiming
from trade.runner.config import BrokerConfig
from trade.runner.identity import validate_strategy_ids, display_name
from trade.venue.live.account_identity import API_KEY_FILES, resolve_crypto_account_id
from trade.venue.mock_venue import MockVenue
from trade.runner.initial_state import initialize_strategies
from trade.monitoring.live_monitoring import (
    LiveMonitoringConfig,
    LiveMonitoringService,
    LiveStateRegistry,
    monitoring_config_from_mapping,
)
from trade.recording.prediction_trace import (
    LivePredictionTraceRecorder,
    PredictionTraceConfig,
)
from trade.recording.persistent_output import OutputLease, prepare_output
from trade.recording.daily_history import DailyHistoryUpdate
from trade.recording.execution_trace import (
    ExecutionTraceConfig,
    LiveExecutionTraceRecorder,
)
from trade.notification.notify import Notify
from trade.notification.backup_reminder import BackupReminder
from trade.notification.ctrader_payout import CTraderPayoutReminder
from trade.notification.telegram_notify import TelegramNotify
from trade.notification.execution_failure import ExecutionFailureNotifications
from trade.venue.live.binance_data_feed import BinanceDataFeed
from trade.core.venue_base import VenueBase
from trade.account.handoff import BinanceHandoff, resolve_routes
from trade.account.manager import CryptoAccountManager
from trade.account.venue import LogicalVenue
from trade.venue.live.crypto_exchange_venue import CryptoExchangeVenue
from trade.core.strategy_base import StrategyBase
from trade.venue.live.ctrader.ctrader_venue import (
    CTraderAuthorizationLost,
    CTraderConnectionUnavailable,
    CTraderOpenApiConnection,
    CTraderRequestError,
    CTraderVenue,
)

SUPPORTED_BINANCE_DATA_SOURCES = {
    "binance",
    "binance_api",
    "binance_public_data",
}


class StrategyLoggerAdapter(logging.LoggerAdapter):
    """Include strategy context in text logs as well as structured records."""

    def process(self, msg, kwargs):
        msg, kwargs = super().process(msg, kwargs)
        context = " ".join(f"{key}={value}" for key, value in self.extra.items())
        return f"{msg} | {context}", kwargs


class RunnerEventType(Enum):
    CLOSED_CANDLE = auto()
    DATA_CHECK = auto()


@dataclass(frozen=True)
class RunnerEvent:
    e_type: RunnerEventType
    group: FeedGroup
    timestamp_ms: int
    received_monotonic: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, kw_only=True)
class LiveVenueConfigBase:
    """Live-only connection data. Secrets are deliberately omitted from repr."""

    venue: str
    path: str
    telegram_token_path: str | None = None


@dataclass(frozen=True, kw_only=True)
class LiveVenueConfigHedge:
    firm: Firm
    hedge: bool = False
    # the rest only required when hedge is true
    cost: Optional[float] = None
    challenge_type: Optional[str] = None
    stage: Optional[str] = None
    hedge_venue: Optional[str] = None
    hedge_key_path: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "firm", Firm.parse(self.firm))


@dataclass(frozen=True, kw_only=True)
class LiveVenueConfigMt5(LiveVenueConfigBase, LiveVenueConfigHedge):
    """Live-only connection data. Secrets are deliberately omitted from repr."""

    login: str
    password: str
    server: str

    profit_target: float
    max_loss: float


@dataclass(frozen=True, kw_only=True)
class LiveVenueConfigCtrader(LiveVenueConfigBase, LiveVenueConfigHedge):
    """Live-only connection data. Secrets are deliberately omitted from repr."""

    trader_login: str
    stage: str = field()

    profit_target: float
    max_loss: float

    def __post_init__(self) -> None:
        if self.firm is None or (isinstance(self.firm, str) and not self.firm.strip()):
            raise ValueError("cTrader firm is required")
        super().__post_init__()
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("cTrader stage must be a nonempty string")
        stage = self.stage.strip()
        if self.firm == Firm.FTMO:
            allowed_stages = ("Demo", "challenge", "verification", "account")
            normalized_stages = {value.casefold(): value for value in allowed_stages}
            if stage.casefold() not in normalized_stages:
                raise ValueError(
                    f"cTrader FTMO stage must be one of {', '.join(allowed_stages)}; "
                    f"got {self.stage!r}"
                )
            stage = normalized_stages[stage.casefold()]
        object.__setattr__(self, "stage", stage)
        if isinstance(self.trader_login, bool) or not str(self.trader_login).isdigit() or int(self.trader_login) <= 0:
            raise ValueError("cTrader trader_login must be a positive integer")
        object.__setattr__(self, "trader_login", str(int(self.trader_login)))
        profit_target = float(self.profit_target)
        max_loss = float(self.max_loss)
        if not math.isfinite(profit_target) or profit_target <= 0:
            raise ValueError("cTrader profit_target must be positive and finite")
        if not math.isfinite(max_loss) or not 0 < max_loss < 1:
            raise ValueError("cTrader max_loss must be between zero and one")
        object.__setattr__(self, "profit_target", profit_target)
        object.__setattr__(self, "max_loss", max_loss)


SUPPORTED_VENUES = {
    "mock": LiveVenueConfigBase,
    "mt5": LiveVenueConfigMt5,
    "ctrader": LiveVenueConfigCtrader,
    "bybit": LiveVenueConfigBase,
    "binance": LiveVenueConfigBase,
    "bitget": LiveVenueConfigBase,
}


def _manages_market_close(venue_config: LiveVenueConfigBase) -> bool:
    return (
        getattr(venue_config, "venue", None) == "ctrader"
        and getattr(venue_config, "stage", None) == "account"
    )


@dataclass
class LiveStrategySpec:
    strategy_id: str
    hash_id: str
    run_live: bool
    model_path: str
    account_id: str = ""
    device: str = "auto"
    compound: bool = True
    enable: bool = True
    base_define: common.BaseDefine = None
    train_config: Any = None
    strategy_config: Any = None
    broker_config: BrokerConfig = None
    venue_config: LiveVenueConfigBase = None
    capital_transfers: tuple[dict, ...] = ()
    bnb_reserve: bool = False
    migrate_from: str | None = None
    source_bnb_reserve: bool = False

    @property
    def display_name(self) -> str:
        return display_name(self.base_define.symbol, self.base_define.interval, self.venue_config.venue, self.hash_id)

    def __post_init__(self) -> None:
        if not isinstance(self.run_live, bool):
            raise TypeError("Live strategy run_live must be a boolean")
        if not isinstance(self.compound, bool):
            raise TypeError("Live strategy compound must be a boolean")
        if not isinstance(self.enable, bool):
            raise TypeError("Live strategy enable must be a boolean")
        venue_name = str(getattr(self.venue_config, "venue", "")).strip().casefold()
        if self.capital_transfers and venue_name not in {"bitget", "binance", "bybit"}:
            raise ValueError("Internal transfers require a crypto venue")
        references = set()
        for item in self.capital_transfers:
            if not isinstance(item, dict) or set(item) != {"reference", "amount"}:
                raise ValueError("Each capital transfer requires reference and amount")
            reference = item["reference"]
            if not isinstance(reference, str) or not reference.strip() or reference in references:
                raise ValueError("Capital transfer references must be unique nonempty strings")
            references.add(reference)
        if venue_name == "ctrader" and self.compound:
            raise ValueError("cTrader live strategies require compound=false")


@dataclass
class StrategyPipeline:
    spec: LiveStrategySpec
    model: ModelHandler
    venue: VenueBase
    strategy: StrategyBase
    feature_factory: Any
    interval_ms: int
    runner_id: str = "live-runner"
    enable: bool = True
    notifier: Notify | None = None
    initial_balance: float | None = None
    start_time: str | None = None
    connection_sync_monotonic: float = 0.0
    notification_keys: set[str] = field(default_factory=set, repr=False)
    market_close_check_cycle_ms: int = field(default=-1, init=False, repr=False)
    market_close_retry: threading.Timer | None = field(default=None, init=False, repr=False)
    market_close_exit_cycle_ms: int = field(default=-1, init=False, repr=False)

    PROFIT_TARGET_OVERSHOOT_MULTIPLIER: ClassVar[float] = 1.02
    ROUND_TRIP_COMMISSION_SIDES: ClassVar[float] = 2.0
    MAX_MARGIN_RATIO: ClassVar[float] = 0.9

    def __post_init__(self) -> None:
        if not isinstance(self.enable, bool):
            raise TypeError("Strategy pipeline enable must be a boolean")

    def set_enabled(self, enable: bool) -> None:
        if not isinstance(enable, bool):
            raise TypeError("Strategy pipeline enable must be a boolean")
        self.enable = enable
        if enable:
            self.notification_keys.clear()

    @property
    def required_bars(self) -> int:
        feature_history = int(self.feature_factory.get_global_min_history())
        model_history = max(1, int(self.model.seq_len)) * 2
        return feature_history + model_history

    def _notify_once(self, key: str, message: str) -> None:
        if key in self.notification_keys:
            return
        logger = getattr(self.venue, "logger", None) or logging.getLogger("trade.live")
        if self.notifier is None:
            logger.error("Notification unavailable | %s", message)
            return
        if self.notifier.send(message):
            self.notification_keys.add(key)
        else:
            logger.error("Notification delivery failed | %s", message)

    @staticmethod
    def _rejected_entry(intent: TradeIntent, reason: str) -> ExecutionReport:
        return ExecutionReport(
            side=("buy" if intent.target_dir == PositionDir.POSITIVE else "sell"),
            requested_quantity=float(intent.order_qty),
            submitted_quantity=0.0,
            decision_price=float(intent.price),
            decision_at_utc=intent.created_at_utc,
            bid=float("nan"),
            ask=float("nan"),
            spread_pct=float("nan"),
            status="rejected",
            reason=reason,
        )

    def _ctrader_entry_quantity(
        self,
        observation: Observation,
        intent: TradeIntent,
    ) -> tuple[float | None, str | None]:
        initial_equity = float(self.spec.broker_config.initial_equity)
        current_equity = float(observation.account.equity)
        price = float(intent.price)
        stop_loss_pct = float(intent.stop_loss_pct)
        take_profit_pct = float(intent.take_profit_pct)
        requested_quantity = float(intent.order_qty)
        config = self.spec.venue_config

        numeric_values = {
            "initial_equity": initial_equity,
            "current_equity": current_equity,
            "price": price,
            "stop_loss_pct": stop_loss_pct,
            "take_profit_pct": take_profit_pct,
            "requested_quantity": requested_quantity,
        }
        invalid = [name for name, value in numeric_values.items() if not math.isfinite(value) or value <= 0]
        if invalid:
            raise ValueError("cTrader entry risk validation received invalid values: " + ", ".join(invalid))

        commission_pct = float(self.spec.broker_config.commission_pct)
        if not math.isfinite(commission_pct) or commission_pct < 0:
            raise ValueError("cTrader commission_pct must be non-negative and finite")

        loss_floor = initial_equity * (1.0 - float(config.max_loss))
        profit_target_equity = initial_equity * (1.0 + float(config.profit_target))
        if current_equity <= loss_floor:
            return None, "max_loss_reached"
        if current_equity >= profit_target_equity:
            return None, "profit_target_reached"

        commission_rate = max(
            0.0,
            commission_pct / 100.0,
        )
        round_trip_commission = commission_rate * self.ROUND_TRIP_COMMISSION_SIDES
        loss_per_unit = price * (stop_loss_pct + round_trip_commission)
        max_loss_quantity = (current_equity - loss_floor) / loss_per_unit
        quantity = min(requested_quantity, max_loss_quantity)

        try:
            normalized_quantity = float(self.venue.normalize_order_quantity(quantity))
        except (TypeError, ValueError):
            return None, "entry_quantity_below_minimum"
        if not math.isfinite(normalized_quantity) or normalized_quantity <= 0 or normalized_quantity > quantity:
            return None, "entry_quantity_below_minimum"
        return normalized_quantity, None

    def _market_close_entry_rejection(self) -> str | None:
        if not _manages_market_close(self.spec.venue_config):
            return None
        required_seconds = (self.spec.strategy_config.fixed_hold_bars + 1) * self.interval_ms / 1000
        try:
            remaining_seconds = self.venue.seconds_until_market_close()
        except CTraderAuthorizationLost:
            raise
        except Exception:
            self.venue.logger.exception("cTrader trading calendar unavailable; entry blocked")
            return "market_schedule_unavailable"
        if remaining_seconds < required_seconds:
            self.venue.logger.info(
                "cTrader entry blocked before market close | remaining_seconds=%.3f required_seconds=%.3f",
                remaining_seconds,
                required_seconds,
            )
            return "market_close_window"
        return None

    def _execute_intent(self, observation: Observation, intent: TradeIntent, *, expired=None):
        if not pipeline_can_trade(self) or (expired is not None and expired()):
            return None
        venue_name = str(getattr(self.spec.venue_config, "venue", "")).strip().casefold()
        if venue_name != "ctrader" or intent.action != ActionType.OPEN:
            return self.venue.execute_action(intent)

        close_rejection = self._market_close_entry_rejection()
        if close_rejection is not None:
            return self._rejected_entry(intent, close_rejection)

        original_quantity = float(intent.order_qty)
        quantity, rejection_reason = self._ctrader_entry_quantity(
            observation,
            intent,
        )
        if rejection_reason is not None:
            current_equity = float(observation.account.equity)
            initial_equity = float(self.spec.broker_config.initial_equity)
            self.set_enabled(False)
            message = (
                f"date={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} | "
                f"runner_id={self.runner_id} | "
                f"strategy_id={self.spec.strategy_id} | "
                f"event={rejection_reason} | "
                f"initial_equity={initial_equity:.2f} | "
                f"current_equity={current_equity:.2f}"
            )
            self._notify_once(rejection_reason, message)
            return self._rejected_entry(intent, rejection_reason)

        assert quantity is not None
        if quantity < original_quantity:
            logger = getattr(self.venue, "logger", None) or logging.getLogger("trade.live")
            logger.info(
                "cTrader entry quantity reduced by account boundary | " "strategy=%s hash=%s symbol=%s requested=%g submitted=%g " "equity=%.2f",
                self.spec.strategy_id,
                self.spec.hash_id,
                self.spec.base_define.symbol,
                original_quantity,
                quantity,
                float(observation.account.equity),
            )
        margin_quantity = quantity
        logger = getattr(self.venue, "logger", None) or logging.getLogger("trade.live")
        try:
            available_margin = float(self.venue.get_available_margin())
            is_buy = intent.target_dir == PositionDir.POSITIVE

            def expected_margin(size: float) -> float:
                value = float(self.venue.get_expected_margin(size, is_buy=is_buy))
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Expected margin must be finite and nonnegative")
                return value

            if not math.isfinite(available_margin) or available_margin < 0:
                raise ValueError("Available margin must be finite and nonnegative")
            margin_limit = available_margin * self.MAX_MARGIN_RATIO
            required_margin = expected_margin(quantity)
            final_margin = required_margin
            # Re-query after scaling: dynamic leverage can make margin nonlinear.
            for _ in range(16):
                if final_margin <= margin_limit:
                    break
                if margin_limit == 0:
                    quantity, final_margin = 0.0, 0.0
                    break
                candidate = quantity * margin_limit / final_margin
                try:
                    normalized = float(self.venue.normalize_order_quantity(candidate))
                except ValueError:
                    quantity, final_margin = 0.0, 0.0
                    break
                if not math.isfinite(normalized) or not 0 < normalized <= candidate:
                    raise ValueError("Invalid normalized margin quantity")
                if normalized >= quantity:
                    raise ValueError("Margin scaling did not reduce quantity")
                quantity = normalized
                final_margin = expected_margin(quantity)
            if final_margin > margin_limit:
                raise RuntimeError("Could not verify an affordable quantity after scaling")
        except CTraderAuthorizationLost:
            raise
        except Exception:
            logger.exception(
                "cTrader margin precheck failed; entry rejected | strategy_id=%s symbol=%s",
                self.spec.strategy_id, self.spec.base_define.symbol,
            )
            return self._rejected_entry(intent, "margin_precheck_failed")

        if quantity < margin_quantity:
            message = (
                f"WARNING | event=margin_quantity_reduced | runner_id={self.runner_id} | "
                f"strategy_id={self.spec.strategy_id} | symbol={self.spec.base_define.symbol} | "
                f"trader_login={self.spec.venue_config.trader_login} | "
                f"required_margin={required_margin:.8g} | available_margin={available_margin:.8g} | "
                f"margin_limit={margin_limit:.8g} | max_margin_ratio={self.MAX_MARGIN_RATIO:.8g} | "
                f"final_required_margin={final_margin:.8g} | margin_currency=account_deposit | "
                f"original_quantity={original_quantity:.8g} | precheck_quantity={margin_quantity:.8g} | "
                f"submitted_quantity={quantity:.8g} | scale_ratio={quantity / margin_quantity:.8g}"
            )
            logger.warning(message)
            # Every reduced entry needs a warning, not one warning per process.
            try:
                if self.notifier is None or not self.notifier.send(message):
                    logger.error("Margin warning delivery failed | %s", message)
            except Exception:
                logger.exception("Margin warning delivery failed | %s", message)
        if quantity == 0:
            return self._rejected_entry(intent, "insufficient_margin_below_minimum")

        # Use the final quantity after loss, volume and margin limits.
        initial_equity = float(self.spec.broker_config.initial_equity)
        current_equity = float(observation.account.equity)
        profit_ceiling = initial_equity * (
            1.0 + float(self.spec.venue_config.profit_target) * self.PROFIT_TARGET_OVERSHOOT_MULTIPLIER
        )
        round_trip_commission = (
            float(self.spec.broker_config.commission_pct) / 100.0 * self.ROUND_TRIP_COMMISSION_SIDES
        )
        max_take_profit_pct = (profit_ceiling - current_equity) / (float(intent.price) * quantity) + round_trip_commission
        if intent.take_profit_pct > max_take_profit_pct:
            logger.info(
                "cTrader take profit reduced by account boundary | "
                "strategy_id=%s original_take_profit_pct=%g submitted_take_profit_pct=%g quantity=%g",
                self.spec.strategy_id, intent.take_profit_pct, max_take_profit_pct, quantity,
            )
            intent.take_profit_pct = max_take_profit_pct
        close_rejection = self._market_close_entry_rejection()
        if close_rejection is not None:
            return self._rejected_entry(intent, close_rejection)
        if not pipeline_can_trade(self) or (expired is not None and expired()):
            return None
        intent.order_qty = quantity
        report = self.venue.execute_action(intent)
        if isinstance(report, ExecutionReport) and quantity < original_quantity:
            report = replace(
                report,
                requested_quantity=original_quantity,
            )
        return report


@dataclass
class FeedGroup:
    market_config: common.MarketDataSourceConfig
    interval_ms: int
    feed: DataFeedBase
    required_bars: int
    pipelines: list[StrategyPipeline]
    last_processed_candle_open_time_ms: Optional[int] = None
    last_received_candle_open_time_ms: Optional[int] = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def name(self) -> str:
        return f"{self.market_config.symbol}_{self.market_config.interval}"


DATA_CHECK_TIMER_DELAY_MS = 10000
MAX_MARKET_RECEIPT_AGE_SECONDS = 30.0


@dataclass(frozen=True)
class LiveRunnerConfiguration:
    strategies: list[LiveStrategySpec]
    runner_id: str
    run_id: str
    output_dir: str
    monitoring: LiveMonitoringConfig | None = None
    prediction_trace: PredictionTraceConfig | None = None
    execution_trace: ExecutionTraceConfig | None = None
    config_path: str | None = None
    backup_reminder_credentials: str | None = None


def _resolve_data_check_timer_interval_ms(
    feed_groups: Iterable[FeedGroup],
) -> tuple[int, int]:
    """Return the shortest feed interval after validating aligned boundaries."""

    interval_entries = [
        (
            group.market_config.interval,
            common.get_interval_ms(group.market_config.interval),
        )
        for group in feed_groups
    ]
    if not interval_entries:
        raise ValueError("LiveRunner requires at least one feed group")
    invalid = [interval for interval, interval_ms in interval_entries if interval_ms <= 0]
    if invalid:
        raise ValueError(f"Invalid feed intervals: {', '.join(invalid)}")

    data_check_timer_interval_ms = min(interval_ms for _, interval_ms in interval_entries)
    data_check_timer_max_ms = max(interval_ms for _, interval_ms in interval_entries)
    incompatible = [f"{interval} ({interval_ms} ms)" for interval, interval_ms in interval_entries if interval_ms % data_check_timer_interval_ms != 0]
    if incompatible:
        raise ValueError(
            "Every feed interval must be an integer multiple of the shortest "
            f"interval ({data_check_timer_interval_ms} ms); incompatible: " + ", ".join(incompatible)
        )
    return data_check_timer_interval_ms, data_check_timer_max_ms


def _expected_closed_candle_open_time_ms(check_boundary_ms: int, interval_ms: int) -> int:
    """Return the latest candle open time that should be closed at a boundary."""

    return check_boundary_ms // interval_ms * interval_ms - interval_ms


def _format_utc_ms(timestamp_ms: int) -> str:
    """Format an epoch-millisecond timestamp for human-readable logs."""

    return datetime.fromtimestamp(
        int(timestamp_ms) / 1000,
        tz=timezone.utc,
    ).strftime(
        "%Y-%m-%d %H:%M:%S.%f"
    )[:-3]


def _resolve_path(config_path: str, value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(f"Path must not be empty in {config_path}")
    if os.path.isabs(raw) or ntpath.isabs(raw):
        return os.path.normpath(raw) if os.path.isabs(raw) else raw
    return os.path.normpath(os.path.join(os.path.dirname(config_path), raw))


def _iter_report_records(path: str) -> Iterable[dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Report file not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise TypeError(f"Expected a JSON object at {path}:{line_number}")
            yield record


def load_params_from_report(
    strategy_entries: list[LiveStrategySpec],
    report_path: str,
) -> None:
    """Find matching JSONL records and fill strategy parameter configs."""

    from trade.runner.backtest_runner import strategy_config_from_dict

    specs_by_hash: dict[str, list[LiveStrategySpec]] = {}
    for spec in strategy_entries:
        specs_by_hash.setdefault(spec.hash_id, []).append(spec)
    params_by_hash: dict[str, dict[str, Any] | None] = dict.fromkeys(specs_by_hash)

    for record in _iter_report_records(report_path):
        params = record["params"]
        hash_id = params["hash"]
        if hash_id in params_by_hash and params_by_hash[hash_id] is None:
            loaded_params = dict(params)
            market_params = loaded_params["common"]
            train_params = loaded_params["train"]
            strategy_params = loaded_params["strategy"]

            for spec in specs_by_hash[hash_id]:
                spec.base_define = common.BaseDefine(**market_params)
                spec.train_config = config_from_dict_train(train_params)
                spec.strategy_config = strategy_config_from_dict(strategy_params)
            params_by_hash[hash_id] = loaded_params
            if all(params is not None for params in params_by_hash.values()):
                break

    missing = sorted(hash_id for hash_id, params in params_by_hash.items() if params is None)
    if missing:
        missing_text = ", ".join(repr(hash_id) for hash_id in missing)
        raise KeyError(f"Hashes {missing_text} were not found in report file {report_path}")


def _venue_section(entry: Mapping[str, Any], venue_kind: str) -> dict[str, Any]:
    target = venue_kind.casefold()
    for key, value in entry.items():
        if str(key).casefold() == target and isinstance(value, Mapping):
            return dict(value)
    for key, value in entry.items():
        names = {part.strip().casefold() for part in str(key).split("/")}
        if target in names and isinstance(value, Mapping):
            return dict(value)
    raise KeyError(f"Missing {venue_kind} venue configuration object")


def _parse_venue_config(
    config_path: str,
    entry: Mapping[str, Any],
    *,
    telegram_token_path: Any = None,
) -> LiveVenueConfigBase:
    venue_name = str(entry.get("venue", "")).strip().casefold()
    if venue_name not in SUPPORTED_VENUES:
        choices = ", ".join(sorted(SUPPORTED_VENUES))
        raise ValueError(f"venue must be one of {choices}; got {venue_name!r}")
    venue_class = SUPPORTED_VENUES[venue_name]

    section = _venue_section(entry, venue_name)
    path = section.get("path")
    if venue_name != "mt5":
        path = os.path.realpath(_resolve_path(config_path, path))
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{venue_name} key directory not found: {path}")
    values = {field.name: section.get(field.name) for field in fields(venue_class) if field.name not in {"venue", "path"}}
    if venue_name != "mock":
        values["telegram_token_path"] = os.path.realpath(_resolve_path(config_path, telegram_token_path))
    return venue_class(
        venue=venue_name,
        path=path,
        **values,
    )


def _strategy_entries(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    strategies = payload.get("strategy")
    if not isinstance(strategies, list) or not all(isinstance(item, Mapping) for item in strategies):
        raise TypeError("Live configuration strategy must be a list of objects")
    return strategies


def _validate_runner_id(value: Any) -> str:
    runner_id = str(value or "").strip() or "live-runner"
    if runner_id in {".", ".."} or "/" in runner_id or "\\" in runner_id or "\x00" in runner_id:
        raise ValueError("runner_id must be a single safe directory name without path separators")
    return runner_id


def _runner_identity_from_payload(
    payload: Mapping[str, Any],
    *,
    runner_id: str | None = None,
) -> tuple[str, str]:
    raw_monitoring = payload.get("monitoring")
    if raw_monitoring is not None and not isinstance(raw_monitoring, Mapping):
        raise TypeError("monitoring must be a JSON object")
    if isinstance(raw_monitoring, Mapping) and "runner_id" in raw_monitoring:
        raise ValueError("runner_id belongs at the configuration root, not inside monitoring")
    final_runner_id = _validate_runner_id(runner_id or os.environ.get("LIVE_RUNNER_ID") or payload.get("runner_id"))
    output_dir = os.path.abspath(
        os.path.join(
            common.PERSISTENCE_DIR,
            "live_runner",
            final_runner_id,
        )
    )
    return final_runner_id, output_dir


def _new_live_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _live_run_output_dir(runner_output_dir: str, run_id: str) -> str:
    _validate_runner_id(run_id)
    return os.path.abspath(runner_output_dir)


def load_live_runner_identity(
    path: str,
    *,
    runner_id: str | None = None,
) -> tuple[str, str]:
    """Read only the runner identity needed to initialize its session log."""

    config_path = os.path.abspath(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError("Live configuration root must be an object")
    return _runner_identity_from_payload(payload, runner_id=runner_id)


def _prediction_trace_config(
    enabled: Any,
    output_dir: str,
) -> PredictionTraceConfig | None:
    if not isinstance(enabled, bool):
        raise TypeError("prediction_trace must be a JSON boolean")
    if not enabled:
        return None
    return PredictionTraceConfig(
        output_dir=os.path.join(output_dir, "prediction_traces"),
    )


def _execution_trace_config(
    enabled: Any,
    output_dir: str,
) -> ExecutionTraceConfig | None:
    if not isinstance(enabled, bool):
        raise TypeError("execution_trace must be a JSON boolean")
    if not enabled:
        return None
    return ExecutionTraceConfig(
        output_dir=os.path.join(output_dir, "execution_traces"),
    )


def load_live_runner_configuration(
    path: str,
    *,
    publish_url: str | None = None,
    runner_id: str | None = None,
    run_id: str | None = None,
) -> LiveRunnerConfiguration:
    """Restore a live runner and scope its outputs to one run directory."""

    config_path = os.path.abspath(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError("Live configuration root must be an object")

    final_runner_id, runner_output_dir = _runner_identity_from_payload(
        payload,
        runner_id=runner_id,
    )
    final_run_id = run_id or _new_live_run_id()
    output_dir = _live_run_output_dir(runner_output_dir, final_run_id)

    raw_strategy_entries = _strategy_entries(payload)
    telegram_token_path = payload.get("telegram_token")
    reserve_paths = payload.get("bnb_reserve_paths", [])
    if not isinstance(reserve_paths, list) or (reserve_paths and not telegram_token_path):
        raise ValueError("bnb_reserve_paths requires a list of Binance directories and Telegram credentials")
    reserve_paths = {os.path.realpath(_resolve_path(config_path, path)) for path in reserve_paths}
    backup_reminder = payload.get("backup_reminder", False)
    if not isinstance(backup_reminder, bool):
        raise TypeError("backup_reminder must be a JSON boolean")
    if backup_reminder and not telegram_token_path:
        raise ValueError("backup_reminder requires telegram_token")
    strategy_entries: list[LiveStrategySpec] = []
    strategies_by_report: dict[str, list[LiveStrategySpec]] = {}
    validate_strategy_ids(raw_strategy_entries)
    for raw_entry in raw_strategy_entries:
        strategy_id = raw_entry["strategy_id"]
        entry = dict(raw_entry)
        if "account_id" in entry:
            raise ValueError(f"Remove account_id from {strategy_id}, account identity is resolved automatically")
        run_live = entry["run_live"]
        compound = entry.get("compound", True)
        enable = entry.get("enable", True)
        if not isinstance(run_live, bool):
            raise TypeError(f"Live strategy {strategy_id!r} run_live must be a JSON boolean")
        if not run_live:
            continue
        if not isinstance(compound, bool):
            raise TypeError(f"Live strategy {strategy_id!r} compound must be a JSON boolean")
        if not isinstance(enable, bool):
            raise TypeError(f"Live strategy {strategy_id!r} enable must be a JSON boolean")
        hash_id = entry["hash"]
        report_path = _resolve_path(config_path, entry["config_path"])
        if not report_path.lower().endswith(".jsonl"):
            raise ValueError(f"Strategy config_path must be a JSONL file: {report_path}")
        model_path = _resolve_path(config_path, entry["model_path"])
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"Model artifact directory not found: {model_path}")
        venue_config = _parse_venue_config(config_path, entry, telegram_token_path=telegram_token_path)
        account_id = ""
        if venue_config.venue in API_KEY_FILES:
            account_id = resolve_crypto_account_id(venue_config.venue, venue_config.path)
        elif venue_config.venue == "mt5":
            account_id = str(venue_config.login)
        migrate_from = None
        if venue_config.venue == "binance":
            section = _venue_section(entry, "binance")
            if "migrate_from" in section:
                migrate_from = os.path.realpath(_resolve_path(config_path, section["migrate_from"]))
                if resolve_crypto_account_id("binance", migrate_from) == account_id:
                    raise ValueError(f"Identical Binance migration accounts for {strategy_id}")
        strategy_entries.append(
            LiveStrategySpec(
                migrate_from=migrate_from,
                source_bnb_reserve=migrate_from in reserve_paths,
                strategy_id=strategy_id,
                account_id=account_id,
                capital_transfers=tuple(entry.get("capital_transfers", ())),
                bnb_reserve=venue_config.venue == "binance" and venue_config.path in reserve_paths,
                hash_id=hash_id,
                run_live=run_live,
                model_path=model_path,
                device=str(entry.get("device", "auto")),
                compound=compound,
                enable=enable,
                broker_config=BrokerConfig(**entry["broker_config"]),
                venue_config=venue_config,
            )
        )

        strategies_by_report.setdefault(report_path, []).append(strategy_entries[-1])

    if not strategy_entries:
        raise ValueError("Live configuration contains no run_live strategies")

    if reserve_paths - {s.venue_config.path for s in strategy_entries if s.bnb_reserve} - {
        s.migrate_from for s in strategy_entries if s.source_bnb_reserve
    }:
        raise ValueError("Unmatched Binance reserve directory")
    for report_path, specs in strategies_by_report.items():
        load_params_from_report(specs, report_path)

    monitoring = monitoring_config_from_mapping(
        payload.get("monitoring"),
        publish_url=publish_url or os.environ.get("LIVE_MONITORING_PUBLISH_URL"),
        runner_id=final_runner_id,
    )
    prediction_trace = _prediction_trace_config(
        payload.get("prediction_trace", False),
        output_dir,
    )
    execution_trace = _execution_trace_config(
        payload.get("execution_trace", False),
        output_dir,
    )
    return LiveRunnerConfiguration(
        strategies=strategy_entries,
        runner_id=final_runner_id,
        run_id=final_run_id,
        output_dir=output_dir,
        monitoring=monitoring,
        prediction_trace=prediction_trace,
        execution_trace=execution_trace,
        config_path=config_path,
        backup_reminder_credentials=(
            _resolve_path(config_path, telegram_token_path) if backup_reminder else None
        ),
    )


def load_live_strategy_specs(path: str) -> list[LiveStrategySpec]:
    """Restore live strategy specifications without starting monitoring."""

    return load_live_runner_configuration(path).strategies


def _optional_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _prepare_market_frame(
    frame: pd.DataFrame,
    base_define: common.BaseDefine,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("Live data feed returned no closed candles")
    prepared = frame.copy()
    prepared["open_time_ms_utc"] = pd.to_numeric(prepared["open_time_ms_utc"], errors="raise").astype("int64")
    prepared["close_time_ms_utc"] = pd.to_numeric(prepared["close_time_ms_utc"], errors="raise").astype("int64")
    prepared = common.attch_open_time_sn(base_define, prepared)
    prepared = common.calculate_thresholds(prepared, base_define)
    return prepared


def _market_view(
    predicted_frame: pd.DataFrame,
) -> MarketView:
    if predicted_frame is None or predicted_frame.empty:
        raise ValueError("Model returned no live predictions")

    row = predicted_frame.iloc[-1]
    raw_signal = _optional_float(row.get("pred"))
    signal = Signal.INVALID if raw_signal is None else Signal(int(raw_signal))

    close = _optional_float(row.get("close"))
    if close is None or close <= 0:
        raise ValueError("Latest closed candle has no valid close price")

    return MarketView(
        price=close,
        open=_optional_float(row.get("open")),
        high=_optional_float(row.get("high")),
        low=_optional_float(row.get("low")),
        close=close,
        signal=signal,
        pred_prob=_optional_float(row.get("pred_prob"), 0.0) or 0.0,
        expected_vol=_optional_float(row.get("expected_vol")),
        bars_to_close=_optional_float(
            row.get("bars_to_close"),
            math.inf,
        ),
    )


class LiveRunner:
    """Coordinate multiple model strategies while fetching each feed only once."""

    CTRADER_INITIAL_BALANCE_TOLERANCE = 0.20
    EXECUTION_RECONCILIATION_LOOKBACK = timedelta(days=7)

    def __init__(
        self,
        specs: list[LiveStrategySpec],
        *,
        logger: Optional[logging.Logger] = None,
        feed_factory: Optional[Callable[[common.MarketDataSourceConfig, int], DataFeedBase]] = None,
        venue_factory: Optional[Callable[[LiveStrategySpec, logging.Logger], Any]] = None,
        notify_factory: Optional[Callable[[LiveStrategySpec, logging.Logger], Notify | None]] = None,
        prediction_callback: Optional[Callable[[StrategyPipeline, int, pd.Series], None]] = None,
        runner_id: str | None = None,
        output_dir: str | None = None,
        run_id: str | None = None,
        output_lease: OutputLease | None = None,
        monitoring_config: LiveMonitoringConfig | None = None,
        prediction_trace_config: PredictionTraceConfig | None = None,
        execution_trace_config: ExecutionTraceConfig | None = None,
        config_path: str | None = None,
        backup_reminder_credentials: str | None = None,
    ):
        if not specs:
            raise ValueError("LiveRunner requires at least one strategy")
        self.logger = logger or logging.getLogger("trade.live")
        self._feed_factory = feed_factory or self._create_feed
        self._ctrader_connections: dict[tuple[str, str], CTraderOpenApiConnection] = {}
        self._venue_factory = venue_factory or self._create_venue
        self._notify_factory = notify_factory or self._create_notifier
        self._prediction_callback = prediction_callback
        self.runner_id = _validate_runner_id(runner_id or (monitoring_config.runner_id if monitoring_config is not None else None))
        self.output_dir = os.path.abspath(output_dir) if output_dir is not None else None
        self.run_id = run_id or _new_live_run_id()
        self._output_lease = output_lease
        self._monitoring_config = monitoring_config
        self._prediction_trace_config = prediction_trace_config
        self._execution_trace_config = execution_trace_config
        self._backup_reminder = (
            BackupReminder(backup_reminder_credentials, self.output_dir, self.logger)
            if backup_reminder_credentials and self.output_dir else None
        )
        self._payout_reminder: CTraderPayoutReminder | None = None
        self._market_schedule_stop = threading.Event()
        self._market_schedule_thread: threading.Thread | None = None
        self._daily_history = (
            DailyHistoryUpdate(
                config_path, self.output_dir, self.runner_id, self.logger,
                is_idle=self._trading_is_idle,
            )
            if config_path and self.output_dir else None
        )
        self._live_registry: LiveStateRegistry | None = None
        self._monitoring_service: LiveMonitoringService | None = None
        self._prediction_trace: LivePredictionTraceRecorder | None = None
        self._execution_trace: LiveExecutionTraceRecorder | None = None
        self._prediction_trace_failed = False
        self._initialized = False
        self._closed = False
        self._stop_requested = threading.Event()
        self.strategy_pipelines: list[StrategyPipeline] = []
        self.feed_groups: list[FeedGroup] = []
        self._events: queue.Queue[RunnerEvent | None] = queue.Queue()
        self._calculation_lock = threading.RLock()
        self._crypto_accounts = []
        self._handoff = None
        self._handoff_thread = None
        self._extra_adapters = []
        self._account_execution = AccountExecution(self.logger)
        self._idle_scheduler = IdleScheduler(self.logger, self.wait_for_execution, self._trading_is_idle)
        self._failure_notifications = ExecutionFailureNotifications(self.runner_id, self.logger)
        self.data_check_timer = None
        self._data_check_timer_interval_ms = 0
        self._next_min_expect_candle_open_time = 0
        self._next_data_check_timer_time_ms = 0
        self._data_check_timer_max_cycle_ms = 0
        self._data_check_timer_cycle_count = 0
        try:
            if self.output_dir is not None and self._output_lease is None:
                self._output_lease = OutputLease(self.output_dir)
                prepare_output(self.output_dir)
            self._build(specs)
            for connection in self._ctrader_connections.values():
                connection.set_account_callbacks(self._ctrader_account_closed, self._on_ctrader_authorization_lost)
                connection.set_recovery_callbacks(self._on_ctrader_recovery_failed, self._on_ctrader_recovery_succeeded)
            if self._prediction_trace_config is not None:
                self._prediction_trace = LivePredictionTraceRecorder(
                    self._prediction_trace_config,
                    self.feed_groups,
                )
            if self._execution_trace_config is not None:
                self._execution_trace = LiveExecutionTraceRecorder(
                    self._execution_trace_config,
                    runner_id=self.runner_id,
                    run_id=self.run_id,
                    logger=self.logger,
                )
                self.logger.info(
                    "Live execution trace started | files=%s",
                    self._execution_trace.paths,
                )
            for pipeline in self.strategy_pipelines:
                register = getattr(
                    pipeline.venue,
                    "set_execution_event_callback",
                    None,
                )
                if callable(register):
                    if self._handoff and pipeline.spec.strategy_id in self._handoff.standby:
                        # Late execution events retain the route on which they originated.
                        destination = self._handoff.standby[pipeline.spec.strategy_id]
                        destination.venue.set_execution_event_callback(
                            lambda event, current=destination: self._record_execution_event(current, event)
                        )
                        pipeline = replace(pipeline)
                    register(
                        lambda event, current=pipeline: self._record_execution_event(
                            current,
                            event,
                        )
                    )
            if self._execution_trace is not None:
                self._reconcile_execution_events()
            self._live_registry = LiveStateRegistry(self.strategy_pipelines)
            if self._monitoring_config is not None:
                self._monitoring_service = LiveMonitoringService(
                    self._monitoring_config,
                    self._live_registry,
                    logger=self.logger,
                )
        except Exception:
            self.close()
            raise

    @classmethod
    def from_config(
        cls,
        path: str,
        logger: Optional[logging.Logger] = None,
        *,
        publish_url: str | None = None,
        runner_id: str | None = None,
    ) -> "LiveRunner":
        configuration = load_live_runner_configuration(
            path,
            publish_url=publish_url,
            runner_id=runner_id,
        )
        return cls.from_configuration(configuration, logger=logger)

    @classmethod
    def from_configuration(
        cls,
        configuration: LiveRunnerConfiguration,
        *,
        logger: Optional[logging.Logger] = None,
        output_lease: OutputLease | None = None,
    ) -> "LiveRunner":
        return cls(
            configuration.strategies,
            logger=logger,
            runner_id=configuration.runner_id,
            output_dir=configuration.output_dir,
            run_id=configuration.run_id,
            output_lease=output_lease,
            monitoring_config=configuration.monitoring,
            prediction_trace_config=configuration.prediction_trace,
            execution_trace_config=configuration.execution_trace,
            config_path=configuration.config_path,
            backup_reminder_credentials=configuration.backup_reminder_credentials,
        )

    @staticmethod
    def _create_feed(
        market_config: common.MarketDataSourceConfig,
        max_len: int,
    ):
        if market_config.data_source.casefold() not in SUPPORTED_BINANCE_DATA_SOURCES:
            raise ValueError(f"Unsupported live data source {market_config.data_source!r}; " "only Binance public kline feeds are currently implemented")

        return BinanceDataFeed(
            market_config.symbol,
            market_config.interval,
            market_config.trading_type,
            max_len=max_len,
        )

    @staticmethod
    def _create_feature_generator(spec: LiveStrategySpec):
        return common.FeatureFactory(
            common.get_interval_ms(spec.base_define.interval),
            feature_conf_list=spec.train_config.feature_conf_list,
        )

    @staticmethod
    def _load_model(spec: LiveStrategySpec):
        return ModelHandler(tarin_out_path=spec.model_path, device=spec.device)

    @staticmethod
    def _create_notifier(
        spec: LiveStrategySpec,
        logger: logging.Logger,
    ) -> Notify | None:
        config = spec.venue_config
        if str(getattr(config, "venue", "")).strip().casefold() == "mock":
            return None
        return TelegramNotify(
            config.telegram_token_path,
            logger=logger,
        )

    def _order_owner(self, spec: LiveStrategySpec) -> str:
        """Keep exchange-side ownership stable for migrated live positions."""
        output_dir = getattr(self, "output_dir", None)
        if output_dir is not None:
            path = os.path.join(output_dir, "order_owners.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    owners = json.load(handle)
                if not isinstance(owners, dict) or not all(isinstance(v, str) and v for v in owners.values()):
                    raise ValueError("Invalid exchange order ownership mapping")
                if spec.strategy_id in owners:
                    return owners[spec.strategy_id]
        return spec.strategy_id

    @staticmethod
    def _bind_ctrader_account(spec: LiveStrategySpec, account_id) -> None:
        if isinstance(account_id, bool) or not str(account_id).isdigit() or int(account_id) <= 0:
            raise ValueError("Resolved cTrader account ID must be a positive integer")
        spec.account_id = str(int(account_id))

    def _create_venue(self, spec: LiveStrategySpec, logger: logging.Logger):
        config = spec.venue_config
        if config.venue == "mock":
            from trade.venue.mock_venue import MockVenue

            return MockVenue(initial_equity=spec.broker_config.initial_equity)
        if config.venue == "mt5":
            from trade.venue.live.mt5.mt5_venue import MT5Venue

            return MT5Venue(
                config.path,
                spec.base_define.symbol,
                int(hashlib.sha256(self._order_owner(spec).encode()).hexdigest()[:8], 16),
                logger=logger,
                login=config.login,
                password=config.password,
                server=config.server,
                firm=config.firm,
            )
        if config.venue == "bybit":
            from trade.venue.live.bybit.bybit_venue import BybitVenue

            return BybitVenue(
                config.path,
                spec.base_define.symbol,
                self._order_owner(spec),
                logger=logger,
            )
        if config.venue == "ctrader":
            connection_path = os.path.realpath(config.path)
            discovery_connection = self._ctrader_connection(
                connection_path,
                "live",
                self.logger,
            )
            account_id, environment = discovery_connection.resolve_account(config.trader_login)
            self._bind_ctrader_account(spec, account_id)
            logger.info(
                "cTrader account route resolved | trader_login=%s account=%s environment=%s",
                config.trader_login,
                account_id,
                environment,
            )
            account_connection = self._ctrader_connection(
                connection_path,
                environment,
                self.logger,
            )
            ctrader_venue = CTraderVenue(
                connection_path,
                spec.base_define.symbol,
                self._order_owner(spec),
                logger=logger,
                trader_login=config.trader_login,
                environment=environment,
                api=account_connection,
                firm=config.firm,
            )
            return ctrader_venue

        if config.venue == "binance":
            from trade.venue.live.binance.binance_venue import BinanceVenue

            return BinanceVenue(
                config.path,
                spec.base_define.symbol,
                self._order_owner(spec),
                logger=logger,
                managed=True,
            )
        if config.venue == "bitget":
            from trade.venue.live.bitget.bitget_venue import BitgetVenue

            return BitgetVenue(
                config.path,
                spec.base_define.symbol,
                self._order_owner(spec),
                logger=logger,
            )
        raise ValueError(f"Unsupported venue: {config.venue}")

    def _ctrader_connection(
        self,
        connection_path: str,
        environment: str,
        logger: logging.Logger,
    ) -> CTraderOpenApiConnection:
        connection_path = os.path.realpath(connection_path)
        environment = str(environment).strip().casefold()
        connection_key = (connection_path, environment)
        connection = self._ctrader_connections.get(connection_key)
        if connection is None:
            connection = CTraderOpenApiConnection(
                connection_path,
                environment=environment,
                logger=logger,
            )
            self._ctrader_connections[connection_key] = connection
        return connection

    @staticmethod
    def _create_strategy(spec: LiveStrategySpec, venue: VenueBase):
        from trade.strategy.strategy_bbm import BbmSignalStrategy, BbmStrategyConfig

        equity = float(venue.account.initial if isinstance(venue, LogicalVenue) else venue.get_account_equity())
        if equity <= 0:
            raise RuntimeError("Venue returned invalid account equity for " f"{spec.strategy_id} ({spec.hash_id})")
        leverage = float(spec.broker_config.leverage)
        data_interval_ms = common.get_interval_ms(spec.base_define.interval)

        held_bars = 0
        position = venue.get_current_state()
        if position.dir in {PositionDir.POSITIVE, PositionDir.NEGATIVE}:
            open_time = venue.get_last_position_open_time()
            if open_time is None:
                logger = logging.getLogger("trade")
                logger.warning(
                    "Open position has no opening timestamp | strategy=%s hash=%s",
                    spec.strategy_id,
                    spec.hash_id,
                )
            else:
                now = datetime.now(timezone.utc)
                if open_time.tzinfo is None:
                    open_time = open_time.replace(tzinfo=timezone.utc)
                else:
                    open_time = open_time.astimezone(timezone.utc)
                elapsed_ms = max(
                    0,
                    int((now - open_time).total_seconds() * 1000),
                )
                held_bars = elapsed_ms // data_interval_ms
        if isinstance(spec.strategy_config, BbmStrategyConfig):
            effective_config = replace(
                spec.strategy_config,
                compound=spec.compound,
            )
            spec.strategy_config = effective_config
            return BbmSignalStrategy(
                config=effective_config,
                init_equity=equity,
                data_interval_ms=data_interval_ms,
                exist_hold_bars=int(held_bars),
                leverage=leverage,
            )
        raise TypeError("Live runner currently supports BbmStrategyConfig, got " f"{type(spec.strategy_config).__name__}")

    @classmethod
    def _validate_ctrader_initial_balance(
        cls,
        spec: LiveStrategySpec,
        venue: VenueBase,
    ) -> float | None:
        venue_name = str(getattr(spec.venue_config, "venue", "")).strip().casefold()
        if venue_name != "ctrader":
            return None

        initial_equity = float(spec.broker_config.initial_equity)
        if not math.isfinite(initial_equity) or initial_equity <= 0:
            raise ValueError("cTrader broker_config.initial_equity must be positive and finite")
        actual_balance = (
            venue.startup_balance if isinstance(venue, CTraderVenue)
            else float(venue.get_dashboard_balance().balance)
        )
        if not math.isfinite(actual_balance) or actual_balance <= 0:
            raise RuntimeError("cTrader returned an invalid account balance")

        lower_balance = initial_equity * (1.0 - cls.CTRADER_INITIAL_BALANCE_TOLERANCE)
        upper_balance = initial_equity * (1.0 + cls.CTRADER_INITIAL_BALANCE_TOLERANCE)
        if actual_balance < lower_balance or actual_balance > upper_balance:
            raise ValueError(
                "cTrader account balance is outside the configured initial_equity "
                "tolerance: "
                f"strategy={spec.strategy_id!r}, initial_equity={initial_equity:g}, "
                f"actual_balance={actual_balance:g}, "
                f"allowed_range=[{lower_balance:g}, {upper_balance:g}]"
            )
        return actual_balance

    def _build(self, specs: list[LiveStrategySpec]) -> None:
        validate_strategy_ids([{"strategy_id": spec.strategy_id} for spec in specs])
        targets = {}
        if self.output_dir:
            specs, targets = resolve_routes(self.output_dir, specs)
        grouped_pipelines: list[tuple[common.MarketDataSourceConfig, list[StrategyPipeline]]] = []

        for spec in specs:
            if not spec.run_live:
                self.logger.info(
                    "Non-live strategy skipped | id=%s hash=%s",
                    spec.strategy_id,
                    spec.hash_id,
                )
                continue

            if _manages_market_close(spec.venue_config):
                hold_bars = getattr(spec.strategy_config, "fixed_hold_bars", None)
                if type(hold_bars) is not int or hold_bars <= 0:
                    raise ValueError(
                        f"cTrader account-stage strategy {spec.strategy_id} requires positive integer fixed_hold_bars"
                    )

            strategy_logger = StrategyLoggerAdapter(
                self.logger,
                {
                    "strategy_id": spec.strategy_id,
                    "hash": spec.hash_id,
                    "symbol": spec.base_define.symbol,
                },
            )
            try:
                model = self._load_model(spec)
                feature_generator = self._create_feature_generator(spec)
            except Exception:
                strategy_logger.exception("Strategy model or feature initialization failed")
                raise
            market_config = common.MarketDataSourceConfig(
                **{field.name: getattr(spec.base_define, field.name) for field in fields(common.MarketDataSourceConfig)}
            )
            feed_entry = next(
                filter(
                    lambda item: item[0] == market_config,
                    grouped_pipelines,
                ),
                None,
            )
            if feed_entry is None:
                feed_pipelines: list[StrategyPipeline] = []
                grouped_pipelines.append((market_config, feed_pipelines))
            else:
                feed_pipelines = feed_entry[1]
            venue = None
            try:
                venue = self._venue_factory(spec, strategy_logger)
                if spec.venue_config.venue == "ctrader" and not isinstance(venue, MockVenue):
                    actual_account = str(venue.get_execution_account_id())
                    if spec.account_id and actual_account != spec.account_id:
                        raise ValueError("cTrader account changed between discovery and venue initialization")
                    self._bind_ctrader_account(spec, actual_account)
                if getattr(spec, "account_id", "") and not isinstance(venue, MockVenue):
                    actual_account = str(venue.get_execution_account_id())
                    if actual_account != spec.account_id:
                        raise ValueError(f"Credential identity changed during startup for {spec.strategy_id}")
                startup_balance = self._validate_ctrader_initial_balance(spec, venue)
                notifier = self._notify_factory(spec, strategy_logger)
                strategy = None
                if not isinstance(venue, CryptoExchangeVenue):
                    strategy = self._create_strategy(spec, venue)
                    strategy.logger = strategy_logger
                self.logger.info(
                    "Venue created | id=%s hash=%s venue=%s",
                    spec.strategy_id,
                    spec.hash_id,
                    type(venue).__name__,
                )
            except Exception:
                strategy_logger.exception("Strategy venue or decision initialization failed")
                shutdown = getattr(venue, "shutdown", None)
                if callable(shutdown):
                    try:
                        shutdown()
                    except Exception:
                        self.logger.exception(
                            "Venue cleanup failed during construction: %s",
                            spec.strategy_id,
                        )
                raise

            pipeline = StrategyPipeline(
                spec=spec,
                model=model,
                venue=venue,
                strategy=strategy,
                feature_factory=feature_generator,
                interval_ms=common.get_interval_ms(spec.base_define.interval),
                runner_id=self.runner_id,
                enable=spec.enable,
                notifier=notifier,
                initial_balance=startup_balance,
            )
            self.strategy_pipelines.append(pipeline)
            feed_pipelines.append(pipeline)

        if not self.strategy_pipelines:
            raise ValueError("LiveRunner requires at least one run_live strategy")

        crypto = {}
        standby = {}
        for pipeline in self.strategy_pipelines:
            if isinstance(pipeline.venue, CryptoExchangeVenue):
                spec = pipeline.spec
                crypto.setdefault((spec.venue_config.venue, spec.account_id), []).append(pipeline)
                if spec.strategy_id in targets:
                    target = targets[spec.strategy_id]
                    adapter = self._venue_factory(target, pipeline.venue.logger)
                    self._extra_adapters.append(adapter)
                    if adapter.get_execution_account_id() != target.account_id or adapter.symbol != pipeline.venue.symbol:
                        raise ValueError(f"Binance destination changed for {spec.strategy_id}")
                    destination = replace(pipeline, spec=target, venue=adapter)
                    standby[spec.strategy_id] = destination
                    crypto.setdefault(("binance", target.account_id), []).append(destination)
        managers = {}
        for pipelines in crypto.values():
            if not self.output_dir:
                raise ValueError("Live crypto accounts require a persistent runner directory")
            manager = CryptoAccountManager(self.output_dir, pipelines)
            self._crypto_accounts.append(manager)
            managers[manager.key] = manager
            waiting = {p.spec.strategy_id for p in pipelines if standby.get(p.spec.strategy_id) is p}
            manager.initialize(standby=waiting)
            for pipeline in pipelines:
                pipeline.venue = LogicalVenue(manager, pipeline.spec.strategy_id)
                if pipeline.spec.strategy_id in waiting:
                    continue
                pipeline.strategy = self._create_strategy(pipeline.spec, pipeline.venue)
                pipeline.strategy.logger = pipeline.venue.logger

        if standby:
            first = next(iter(standby.values()))
            source = next(p.venue.manager for p in self.strategy_pipelines if p.spec.strategy_id in standby)
            self._handoff = BinanceHandoff(source, managers["binance", first.spec.account_id], standby)

        for market_config, pipelines in grouped_pipelines:
            required_bars = max(pipeline.required_bars for pipeline in pipelines)
            interval_ms = common.get_interval_ms(market_config.interval)

            feed = self._feed_factory(market_config, required_bars + 500)
            self.feed_groups.append(
                FeedGroup(
                    market_config=market_config,
                    interval_ms=interval_ms,
                    feed=feed,
                    required_bars=required_bars,
                    pipelines=pipelines,
                )
            )

        self.logger.info(
            "Live runner built | strategies=%d shared_feeds=%d",
            len(self.strategy_pipelines),
            len(self.feed_groups),
        )

    def _ctrader_account_pipelines(self, connection, account_id):
        return [p for p in self.strategy_pipelines
                if pipeline_connection(p) is connection and p.venue.account_id == account_id]

    def _ctrader_account_closed(self, connection, account_id):
        affected = self._ctrader_account_pipelines(connection, account_id)
        return bool(affected) and all(p.venue.market_is_scheduled_closed() for p in affected)

    def _on_ctrader_authorization_lost(self, connection, account_id, request):
        if not self._closed:
            self._failure_notifications.connection_transition(
                connection, self._ctrader_account_pipelines(connection, account_id),
                "account_unauthorized", f"Trading account is not authorized | account={account_id} | request={request}",
            )

    def _on_ctrader_recovery_failed(self, connection, reason: str) -> None:
        self._connection_transition(connection, "paused", reason)

    def _on_ctrader_recovery_succeeded(self, connection) -> None:
        self._connection_transition(connection, "recovered", "Connection, authentication and account synchronization succeeded")

    def _connection_transition(self, connection, event, reason):
        if self._closed:
            return
        affected = [pipeline for pipeline in self.strategy_pipelines
                    if pipeline_connection(pipeline) is connection]
        registry = getattr(self, "_live_registry", None)
        if registry is not None:
            registry.connection_changed(affected)
        self._failure_notifications.connection_transition(
            connection, affected, event, reason,
        )

    def set_strategy_enabled(self, strategy_id: str, enable: bool) -> None:
        """Enable or disable one constructed strategy while the runner is active."""

        if not isinstance(enable, bool):
            raise TypeError("Strategy enable must be a boolean")
        matches = [pipeline for pipeline in self.strategy_pipelines if pipeline.spec.strategy_id == strategy_id]
        if not matches:
            raise KeyError(f"Unknown live strategy ID: {strategy_id!r}")
        if len(matches) > 1:
            raise ValueError(f"Duplicate live strategy ID: {strategy_id!r}")
        matches[0].set_enabled(enable)
        self.logger.info(
            "Live strategy runtime state changed | strategy_id=%s enable=%s",
            strategy_id,
            enable,
        )

    def _start_data_check_timer(self):
        if self._closed:
            return
        now_ms = int(time.time() * 1000)
        self._next_min_expect_candle_open_time = (now_ms // self._data_check_timer_interval_ms) * self._data_check_timer_interval_ms
        self._next_data_check_timer_time_ms = self._next_min_expect_candle_open_time + self._data_check_timer_interval_ms + DATA_CHECK_TIMER_DELAY_MS
        delay_seconds = (self._next_data_check_timer_time_ms - now_ms) / 1000.0
        self.logger.debug(
            "DATA_CHECK timer scheduled | now_utc=%s shortest_interval_ms=%d " "expected_shortest_open_time_utc=%s fire_time_utc=%s " "delay_seconds=%.3f",
            _format_utc_ms(now_ms),
            self._data_check_timer_interval_ms,
            _format_utc_ms(self._next_min_expect_candle_open_time),
            _format_utc_ms(self._next_data_check_timer_time_ms),
            delay_seconds,
        )
        self.data_check_timer = threading.Timer(delay_seconds, self._data_check_timer_handler)
        self.data_check_timer.daemon = True
        self.data_check_timer.start()

    def _data_check_timer_handler(self):
        if self._closed:
            return
        notifications = []
        now_ms = int(time.time() * 1000)
        drift_ms = now_ms - self._next_data_check_timer_time_ms
        if abs(drift_ms) > 100:
            self.logger.warning(
                "DATA_CHECK timer drift too large | drift_ms=%d " "scheduled_utc=%s actual_utc=%s",
                drift_ms,
                _format_utc_ms(self._next_data_check_timer_time_ms),
                _format_utc_ms(now_ms),
            )
        check_boundary_ms = self._next_min_expect_candle_open_time + self._data_check_timer_interval_ms
        self.logger.debug(
            "DATA_CHECK timer fired | actual_utc=%s scheduled_utc=%s " "drift_ms=%d check_boundary_utc=%s feed_groups=%d",
            _format_utc_ms(now_ms),
            _format_utc_ms(self._next_data_check_timer_time_ms),
            drift_ms,
            _format_utc_ms(check_boundary_ms),
            len(self.feed_groups),
        )
        for group in self.feed_groups:
            if check_boundary_ms % group.interval_ms == 0:
                self._submit_market_close_checks(group, check_boundary_ms - group.interval_ms)
            with group.lock:
                last_processed_candle_open_time_ms = group.last_processed_candle_open_time_ms
                last_received = group.last_received_candle_open_time_ms
                if last_received is not None and last_processed_candle_open_time_ms is not None:
                    last_processed_candle_open_time_ms = max(last_processed_candle_open_time_ms, last_received)
            expected_open_time_ms = _expected_closed_candle_open_time_ms(
                check_boundary_ms,
                group.interval_ms,
            )
            if last_processed_candle_open_time_ms is None:
                self.logger.debug(
                    "DATA_CHECK group skipped before initialization | symbol=%s " "interval=%s expected_open_time_utc=%s",
                    group.market_config.symbol,
                    group.market_config.interval,
                    _format_utc_ms(expected_open_time_ms),
                )
                continue
            lag_ms = expected_open_time_ms - last_processed_candle_open_time_ms
            missing = lag_ms > 0
            self.logger.debug(
                "DATA_CHECK group evaluated | symbol=%s interval=%s interval_ms=%d "
                "check_boundary_utc=%s expected_open_time_utc=%s "
                "last_processed_open_time_utc=%s lag_ms=%d missing=%s",
                group.market_config.symbol,
                group.market_config.interval,
                group.interval_ms,
                _format_utc_ms(check_boundary_ms),
                _format_utc_ms(expected_open_time_ms),
                _format_utc_ms(last_processed_candle_open_time_ms),
                lag_ms,
                missing,
            )
            if missing:
                self.logger.warning(
                    "Candle missing at DATA_CHECK | symbol=%s interval=%s " "expected_open_time_utc=%s last_processed_open_time_utc=%s " "lag_ms=%d",
                    group.market_config.symbol,
                    group.market_config.interval,
                    _format_utc_ms(expected_open_time_ms),
                    _format_utc_ms(last_processed_candle_open_time_ms),
                    lag_ms,
                )
                self._events.put(
                    RunnerEvent(
                        e_type=RunnerEventType.DATA_CHECK,
                        group=group,
                        timestamp_ms=expected_open_time_ms,
                    )
                )
                for pipeline in group.pipelines:
                    if not pipeline.enable:
                        continue
                    message = (
                        "WARNING: Candle missing at DATA_CHECK | "
                        f"strategy_id={pipeline.spec.strategy_id} hash={pipeline.spec.hash_id} "
                        f"symbol={group.market_config.symbol} interval={group.market_config.interval} "
                        f"expected_open_time_utc={_format_utc_ms(expected_open_time_ms)} "
                        f"last_processed_open_time_utc={_format_utc_ms(last_processed_candle_open_time_ms)} "
                        f"check_delay_ms={DATA_CHECK_TIMER_DELAY_MS} lag_ms={lag_ms}"
                    )
                    notifications.append((pipeline, message))
        self._start_data_check_timer()
        # Queue every missing candle and schedule the next check before network I/O.
        for pipeline, message in notifications:
            self._send_warning(pipeline, message, "DATA_CHECK")

    @staticmethod
    def _sync_startup_leverage(managers):
        targets = [target for manager in managers for target in manager.startup_leverage_targets()]
        for adapter, target in targets:
            adapter.ensure_leverage(target)

    def initialize(self) -> None:
        if self._closed:
            raise RuntimeError("LiveRunner is already closed")
        if self._initialized:
            return

        self._data_check_timer_interval_ms, self._data_check_timer_max_cycle_ms = _resolve_data_check_timer_interval_ms(self.feed_groups)

        for group in self.feed_groups:
            group.interval_ms = common.get_interval_ms(group.market_config.interval)
            group.feed.initialize_cache(group.required_bars, group.interval_ms)
            initial = group.feed.get_latest_data()
            if initial is None or initial.empty:
                raise RuntimeError(f"Failed to warm live feed: {group.market_config}")
            group.last_processed_candle_open_time_ms = int(initial.iloc[-1]["open_time_ms_utc"])
            self.logger.info(
                "Live feed ready | source=%s symbol=%s interval=%s bars=%d",
                group.market_config.data_source,
                group.market_config.symbol,
                group.market_config.interval,
                len(initial),
            )

        if self._prediction_trace is not None:
            for group in self.feed_groups:
                warmup = group.feed.get_latest_data()
                if warmup is None or warmup.empty:
                    raise RuntimeError("Live feed has no warm-up data for prediction trace")
                self._record_prediction_trace(
                    "record_warmup",
                    group,
                    warmup,
                )
            if self._prediction_trace is not None:
                self.logger.info(
                    "Live prediction trace started | files=%s",
                    self._prediction_trace.paths,
                )

        if self.output_dir is not None:
            initialize_strategies(
                os.path.join(self.output_dir, "initial.json"),
                self.strategy_pipelines,
            )

            if self._daily_history is not None:
                self._daily_history.register(self.strategy_pipelines)

        self._sync_startup_leverage(self._crypto_accounts)
        if self._handoff:
            if self._daily_history:
                target = self._handoff.target
                self._daily_history.managers[target.key] = target
            self._handoff.advance()

        ctrader_venues = {}
        for pipeline in self.strategy_pipelines:
            venue = pipeline.venue
            if isinstance(venue, CTraderVenue):
                key = (venue.api, venue.account_id, venue.symbol_id)
                owner = ctrader_venues.setdefault(key, venue)
                venue.market_calendar = owner.market_calendar

        for group in self.feed_groups:
            group.feed.start(
                lambda open_time_ms, target=group: self._receive_closed_candle(target, open_time_ms)
            )
        self._start_data_check_timer()
        for manager in self._crypto_accounts:
            manager.worker.start()
            if manager.bnb:
                manager.bnb.start()
        self._initialized = True
        if self._handoff and self._handoff.standby:
            self._handoff_thread = threading.Thread(target=self._advance_handoff, name="binance-handoff", daemon=True)
            self._handoff_thread.start()
        if ctrader_venues:
            self._market_schedule_thread = threading.Thread(
                target=self._maintain_ctrader_schedules, args=(list(ctrader_venues.values()),),
                name="ctrader-market-schedules", daemon=True,
            )
            self._market_schedule_thread.start()
        if self._monitoring_service is not None:
            self._monitoring_service.start()
        self._payout_reminder = CTraderPayoutReminder(self.strategy_pipelines, self.output_dir, self.logger)
        self._payout_reminder.start()
        self.logger.info(
            "WebSocket feeds started | data_check_timer_interval_ms=%d delay_ms=%d",
            self._data_check_timer_interval_ms,
            DATA_CHECK_TIMER_DELAY_MS,
        )

    def _receive_closed_candle(self, group, open_time_ms):
        received = time.monotonic()
        if self._closed:
            return
        with group.lock:
            previous = group.last_received_candle_open_time_ms
            group.last_received_candle_open_time_ms = max(previous or open_time_ms, open_time_ms)
        self._submit_market_close_checks(group, open_time_ms)
        self._events.put(RunnerEvent(
            RunnerEventType.CLOSED_CANDLE, group, open_time_ms, received,
        ))

    def _record_prediction_trace(self, method: str, *args) -> None:
        recorder = self._prediction_trace
        if recorder is None or self._prediction_trace_failed:
            return
        try:
            getattr(recorder, method)(*args)
        except Exception:
            self._prediction_trace_failed = True
            self.logger.exception("Live prediction trace disabled after a write failure")
            try:
                recorder.close()
            except Exception:
                self.logger.exception("Live prediction trace cleanup failed")
            self._prediction_trace = None

    def _predict(self, pipeline: StrategyPipeline, features: pd.DataFrame) -> pd.DataFrame:
        sequence_length = int(pipeline.model.seq_len)
        if len(features) < sequence_length:
            raise RuntimeError(f"Insufficient live features for model window: " f"need={sequence_length}, actual={len(features)}")
        latest_window = features.iloc[-sequence_length:].copy()
        predicted, _ = pipeline.model.predict(
            latest_window,
            kline_interval_ms=pipeline.interval_ms,
            is_live=True,
            batch_size=1,
            diff_thresh=None,
            show_feature_distribution = False
        )
        return predicted

    def _dispatch_invalid_to_group(
        self, group: FeedGroup, candle_open_time_ms: int,
        received_monotonic: float | None = None,
    ):
        try:
            frame = group.feed.get_latest_data()
        except Exception:
            frame = None
            self.logger.exception(
                "Failed to read cached data for INVALID dispatch | " "symbol=%s interval=%s",
                group.market_config.symbol,
                group.market_config.interval,
            )
        market = self._invalid_market_view(frame)
        candle_open_time_utc = pd.Timestamp(
            candle_open_time_ms,
            unit="ms",
            tz="UTC",
        ).to_pydatetime()
        for pipeline in group.pipelines:
            if not pipeline_can_trade(pipeline, received_monotonic):
                continue
            self._submit_strategy(
                pipeline, market, pd.Series({"pred": Signal.INVALID.value}),
                candle_open_time_utc, received_monotonic,
            )

    @staticmethod
    def _execution_account(pipeline):
        spec = pipeline.spec
        venue = spec.venue_config.venue.casefold()
        if venue == "mt5":
            # MT5 uses a process-wide terminal connection.
            return (venue, "terminal")
        account = spec.venue_config.trader_login if venue == "ctrader" else spec.account_id
        return venue, str(account)

    def _submit_market_close_checks(self, group: FeedGroup, cycle_ms: int) -> None:
        for pipeline in group.pipelines:
            if not _manages_market_close(pipeline.spec.venue_config):
                continue
            self._queue_market_close_check(pipeline, cycle_ms)

    def _queue_market_close_check(self, pipeline, cycle_ms, deadline=None):
        while not self._closed:
            try:
                self._account_execution.submit(
                    self._execution_account(pipeline),
                    lambda: self._check_market_close(pipeline, cycle_ms, deadline),
                )
                return
            except (queue.Full, RuntimeError):
                if self._closed:
                    return
                self.logger.exception(
                    "cTrader market-close check could not be queued | strategy_id=%s",
                    pipeline.spec.strategy_id,
                )
                if deadline is None or self._market_schedule_stop.wait(1):
                    return

    def _check_market_close(self, pipeline: StrategyPipeline, cycle_ms: int, deadline=None) -> None:
        if self._closed or cycle_ms < pipeline.market_close_check_cycle_ms:
            return
        confirming_exit = pipeline.market_close_exit_cycle_ms == pipeline.market_close_check_cycle_ms
        if deadline is None:
            if cycle_ms == pipeline.market_close_check_cycle_ms:
                return
            confirming_exit = confirming_exit and pipeline.market_close_retry is not None
            if pipeline.market_close_retry is not None:
                pipeline.market_close_retry.cancel()
            pipeline.market_close_check_cycle_ms = cycle_ms
            deadline = time.monotonic() + pipeline.interval_ms / 1000
        pipeline.market_close_retry = None

        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("Market-close check expired before a flat position was confirmed")
            remaining_seconds = pipeline.venue.seconds_until_market_close()
            if not 0 < remaining_seconds <= pipeline.interval_ms / 1000:
                if confirming_exit:
                    deadline = time.monotonic()
                    raise RuntimeError("Market-close window ended before a flat position was confirmed")
                return
            deadline = min(deadline, time.monotonic() + remaining_seconds)
            pipeline.market_close_exit_cycle_ms = cycle_ms
            flat, report = pipeline.venue.close_before_market_shutdown(
                TradeIntent(ActionType.CLOSE, reason="market_close_window"), deadline,
            )
            if flat:
                return
            self._record_execution(pipeline, report)
            if report is not None:
                self.logger.info(
                    "cTrader market-close exit | strategy_id=%s remaining_seconds=%.3f status=%s",
                    pipeline.spec.strategy_id, remaining_seconds, report.status,
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Market-close window expired with an unconfirmed exit")
        except CTraderAuthorizationLost:
            return
        except Exception as exc:
            self.logger.exception(
                "cTrader market-close check or exit failed | strategy_id=%s", pipeline.spec.strategy_id,
            )
            self._failure_notifications.notify(
                pipeline, execution_id=f"market-close-{cycle_ms}", status="failed",
                order_role="exit",
                reason=f"Market-close check or exit raised {self._failure_notifications.exception_reason(exc)}",
            )
        if self._closed:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        delay = min(5.0, remaining, max(0.25, remaining / 2))
        timer = threading.Timer(delay, self._queue_market_close_check, args=(pipeline, cycle_ms, deadline))
        timer.daemon = True
        pipeline.market_close_retry = timer
        timer.start()

    def _submit_strategy(self, pipeline, market, prediction, candle_at, received_monotonic):
        received = time.monotonic() if received_monotonic is None else received_monotonic
        if not pipeline_can_trade(pipeline, received):
            return None
        prediction = prediction.copy(deep=True)
        market = replace(market)

        registry = getattr(self, "_live_registry", None)
        if registry is not None:
            registry.record_prediction(pipeline, prediction, market, candle_at)

        def record_status(status, reason):
            if registry is not None:
                registry.record_execution_status(pipeline, candle_at, status, reason)

        queued_at = time.monotonic()

        def execute():
            with StageTiming(self.logger, "account_execution", pipeline.spec.strategy_id, candle_at,
                             received_monotonic=received, queued_monotonic=queued_at) as timing:
                timing.outcome = "skipped"
                if self._closed or not pipeline_can_trade(pipeline, received):
                    record_status("skipped", "Runner stopped, strategy disabled or connection unavailable")
                    return
                try:
                    intent = self._dispatch(pipeline, market, candle_at, received)
                    if intent is not None:
                        timing.call("live_record", self._record_live_cycle, pipeline, prediction, market, intent, candle_at)
                        timing.outcome = "completed"
                    else:
                        record_status("skipped", "Signal expired or strategy disabled")
                except CTraderAuthorizationLost:
                    record_status("skipped", "cTrader account authorization unavailable")
                except Exception as exc:
                    timing.outcome = "failed"
                    record_status("failed", "Strategy execution failed; see runner logs")
                    self.logger.exception(
                        "Strategy dispatch or recording failed; skipping candle without retry | "
                        "strategy_id=%s hash=%s symbol=%s open_time_utc=%s",
                        pipeline.spec.strategy_id, pipeline.spec.hash_id,
                        pipeline.spec.base_define.symbol, candle_at.isoformat(),
                    )
                    if not pipeline_can_trade(pipeline, received):
                        return
                    self._failure_notifications.notify(
                        pipeline, execution_id=f"candle-{candle_at.isoformat()}",
                        status="failed", event_at=candle_at,
                        reason=f"Account query, decision or submission raised {self._failure_notifications.exception_reason(exc)}; "
                               "execution outcome may be unknown; see runner logs before retrying",
                    )

        try:
            return self._account_execution.submit(self._execution_account(pipeline), execute)
        except (queue.Full, RuntimeError):
            record_status("skipped", "Execution queue unavailable")
            self._failure_notifications.notify(
                pipeline, execution_id=f"candle-{candle_at.isoformat()}",
                status="failed", reason="Execution queue unavailable", event_at=candle_at,
            )
            self.logger.exception(
                "Strategy task rejected; execution queue unavailable | strategy_id=%s",
                pipeline.spec.strategy_id,
            )
            return None

    def wait_for_execution(self):
        """Wait for submitted strategy tasks without changing their order."""
        self._account_execution.wait()

    @contextmanager
    def _handoff_window(self):
        # Never wait for inference while holding the two account locks.
        acquired = self._calculation_lock.acquire(blocking=False)
        try:
            yield acquired and self._trading_is_idle()
        finally:
            if acquired:
                self._calculation_lock.release()

    def _advance_handoff(self):
        while self._handoff.standby and not self._stop_requested.wait(5):
            if not self._trading_is_idle():
                continue
            try:
                self._handoff.advance(self._handoff_window)
                if self._handoff.target.unallocated <= 0:
                    self._stop_requested.wait(25)
            except Exception:
                self.logger.exception("Binance handoff deferred until the next reconciliation")
                self._stop_requested.wait(25)

    def _trading_is_idle(self) -> bool:
        if self._closed or self._stop_requested.is_set() or not self._events.empty():
            return False
        if not self._calculation_lock.acquire(blocking=False):
            return False
        try:
            return self._events.empty() and self._account_execution.is_idle()
        finally:
            self._calculation_lock.release()

    def _maintain_ctrader_schedules(self, venues: list[CTraderVenue]) -> None:
        stop = self._market_schedule_stop
        while not stop.is_set():
            if not self._trading_is_idle():
                stop.wait(1)
                continue
            for venue in venues:
                if stop.is_set() or not self._trading_is_idle():
                    break
                if not venue.api.trading_ready or venue.market_is_scheduled_closed():
                    continue
                try:
                    venue.refresh_market_schedule()
                except CTraderConnectionUnavailable:
                    continue
                except CTraderRequestError as exc:
                    if exc.error_code != "CANT_ROUTE_REQUEST":
                        self.logger.exception("cTrader market calendar refresh failed | symbol=%s", venue.symbol)
                except Exception:
                    self.logger.exception("cTrader market calendar refresh failed | symbol=%s", venue.symbol)
            stop.wait(60)

    def _send_warning(self, pipeline: StrategyPipeline, message: str, category: str) -> None:
        try:
            notifier = pipeline.notifier
            if notifier is None or not notifier.send(message):
                self.logger.error("%s warning delivery failed | strategy_id=%s", category, pipeline.spec.strategy_id)
        except Exception:
            self.logger.exception("%s warning delivery failed | strategy_id=%s", category, pipeline.spec.strategy_id)

    def _skip_expired_market(
        self,
        pipeline: StrategyPipeline,
        candle_open_time_utc: datetime,
        received_monotonic: float | None,
    ) -> bool:
        if received_monotonic is None:
            return False
        age_seconds = time.monotonic() - received_monotonic
        if age_seconds <= MAX_MARKET_RECEIPT_AGE_SECONDS:
            return False
        message = (
            "WARNING: Strategy execution skipped because market data is too old | "
            f"strategy_id={pipeline.spec.strategy_id} hash={pipeline.spec.hash_id} "
            f"symbol={pipeline.spec.base_define.symbol} "
            f"candle_open_time_utc={candle_open_time_utc.isoformat()} "
            f"receipt_age_seconds={age_seconds:.3f} "
            f"limit_seconds={MAX_MARKET_RECEIPT_AGE_SECONDS:g}"
        )
        self.logger.warning(message)
        self._send_warning(pipeline, message, "Market age")
        return True

    @staticmethod
    def _sync_recovered_position(pipeline, observation):
        connection = pipeline_connection(pipeline)
        if connection is None:
            return
        recovered_at = connection.last_recovered_monotonic
        if recovered_at <= pipeline.connection_sync_monotonic:
            return
        from trade.strategy.strategy_bbm import BbmSignalStrategy

        strategy = pipeline.strategy
        if isinstance(strategy, BbmSignalStrategy):
            held_bars = 0
            if observation.position.dir != PositionDir.FLAT:
                opened_at = pipeline.venue.get_last_position_open_time()
                if opened_at is None:
                    raise RuntimeError("Cannot resume a held position without its opening timestamp")
                if opened_at.tzinfo is None:
                    opened_at = opened_at.replace(tzinfo=timezone.utc)
                candle_end = observation.candle_open_time_utc + timedelta(milliseconds=pipeline.interval_ms)
                held_bars = max(0, int((candle_end - opened_at).total_seconds() * 1000) // pipeline.interval_ms)
            # The next strategy.process call increments the observed holding count.
            strategy.position_hold_bars = max(0, held_bars - 1)
            strategy.previous_position_dir = observation.position.dir
            strategy._last_candle_open_time_utc = None
        pipeline.connection_sync_monotonic = recovered_at

    def _dispatch(
        self,
        pipeline: StrategyPipeline,
        market: MarketView,
        candle_open_time_utc: datetime,
        received_monotonic: float | None = None,
    ) -> TradeIntent | None:
        if (
            _manages_market_close(pipeline.spec.venue_config)
            and int(candle_open_time_utc.timestamp() * 1000) == pipeline.market_close_exit_cycle_ms
        ):
            return None
        with StageTiming(self.logger, "dispatch", pipeline.spec.strategy_id, candle_open_time_utc) as timing:
            timing.outcome = "skipped"
            receipt = time.monotonic() if received_monotonic is None else received_monotonic
            if not pipeline_can_trade(pipeline, receipt) or self._skip_expired_market(pipeline, candle_open_time_utc, received_monotonic):
                return None
            if isinstance(pipeline.venue, (CTraderVenue, LogicalVenue)):
                position, account = timing.call("account_snapshot", pipeline.venue.get_execution_state)
            else:
                position = timing.call("position", pipeline.venue.get_current_state)
                equity = timing.call("equity", pipeline.venue.get_account_equity)
                account = AccountView(equity=float(equity))
            if (
                isinstance(pipeline.venue, LogicalVenue) and position.dir == PositionDir.FLAT
                and pipeline.spec.strategy_id in pipeline.venue.manager.draining
            ):
                self.logger.info("Waiting for Binance handoff | strategy_id=%s", pipeline.spec.strategy_id)
                return None
            observation = Observation(
                market=market,
                position=position,
                account=account,
                candle_open_time_utc=candle_open_time_utc,
                daily_reset_date=timing.call("daily_reset", pipeline.venue.get_daily_reset_date, candle_open_time_utc),
            )
            if not pipeline_can_trade(pipeline, receipt) or self._skip_expired_market(pipeline, candle_open_time_utc, received_monotonic):
                return None
            timing.call("recovery_sync", self._sync_recovered_position, pipeline, observation)
            if not pipeline_can_trade(pipeline, receipt):
                return None
            intent = timing.call("decision", pipeline.strategy.process, observation)
            if not pipeline_can_trade(pipeline, receipt) or self._skip_expired_market(pipeline, candle_open_time_utc, received_monotonic):
                return None
            expired_before_order = False

            def expired():
                nonlocal expired_before_order
                expired_before_order = not pipeline_can_trade(pipeline, receipt) or self._skip_expired_market(
                    pipeline, candle_open_time_utc, received_monotonic,
                )
                return expired_before_order

            execution_report = timing.call("execute_intent", pipeline._execute_intent, observation, intent, expired=expired)
            connection = pipeline_connection(pipeline)
            if expired_before_order or (connection is not None and not connection.accepts_market(receipt)):
                if isinstance(execution_report, ExecutionReport):
                    timing.call("execution_record", self._record_execution, pipeline, execution_report)
                return None
            if intent.action != ActionType.NOOP and not isinstance(execution_report, ExecutionReport):
                self._failure_notifications.notify(
                    pipeline, execution_id=f"candle-{candle_open_time_utc.isoformat()}",
                    status="unknown", order_role=intent.action.value,
                    quantity=intent.order_qty,
                    reason="Order execution returned no report; verify exchange state before retrying",
                )
            timing.call("execution_record", self._record_execution, pipeline, execution_report)
            self.logger.info(
                "Strategy processed | id=%s hash=%s symbol=%s signal=%s action=%s",
                pipeline.spec.strategy_id,
                pipeline.spec.hash_id,
                pipeline.spec.base_define.symbol,
                market.signal.name,
                intent.action.value,
            )
            timing.outcome = "completed"
            return intent

    @staticmethod
    def _trace_account_fields(pipeline):
        config = getattr(pipeline.spec, "venue_config", None)
        if getattr(config, "venue", "") == "ctrader":
            return {"account_id": "", "trader_login": str(config.trader_login)}
        return {"account_id": pipeline.venue.get_execution_account_id(), "trader_login": ""}

    def _record_execution(
        self,
        pipeline: StrategyPipeline,
        report: Any,
    ) -> None:
        if not isinstance(report, ExecutionReport):
            return
        connection = pipeline_connection(pipeline)
        if connection is None or connection.trading_ready:
            self._failure_notifications.report(pipeline, report)
        recorder = getattr(self, "_execution_trace", None)
        try:
            if recorder is None:
                return
            venue_symbol = pipeline.venue.get_execution_symbol()
            recorder.record(
                report,
                strategy_id=pipeline.spec.strategy_id,
                strategy_hash=pipeline.spec.hash_id,
                venue=pipeline.spec.venue_config.venue,
                **self._trace_account_fields(pipeline),
                strategy_symbol=pipeline.spec.base_define.symbol,
                venue_symbol=venue_symbol,
            )
        except Exception:
            self.logger.exception(
                "Live execution trace enqueue failed | strategy=%s",
                pipeline.spec.strategy_id,
            )
        finally:
            activate = getattr(
                pipeline.venue,
                "activate_execution_updates",
                None,
            )
            if callable(activate) and float(report.submitted_quantity or 0.0) > 0:
                activate(report.execution_id)

    def _record_execution_event(
        self,
        pipeline: StrategyPipeline,
        event: ExecutionEvent,
    ) -> None:
        self._failure_notifications.event(pipeline, event)
        recorder = getattr(self, "_execution_trace", None)
        if recorder is None:
            return
        try:
            recorder.record_event(
                event,
                strategy_id=pipeline.spec.strategy_id,
                strategy_hash=pipeline.spec.hash_id,
                venue=pipeline.spec.venue_config.venue,
                **self._trace_account_fields(pipeline),
                strategy_symbol=pipeline.spec.base_define.symbol,
                venue_symbol=pipeline.venue.get_execution_symbol(),
            )
        except Exception:
            self.logger.exception(
                "Live execution event trace enqueue failed | strategy=%s",
                pipeline.spec.strategy_id,
            )

    def _reconcile_execution_events(self) -> None:
        since_utc = datetime.now(timezone.utc) - self.EXECUTION_RECONCILIATION_LOOKBACK
        for pipeline in self.strategy_pipelines:
            reconcile = getattr(
                pipeline.venue,
                "reconcile_execution_events",
                None,
            )
            if not callable(reconcile):
                continue
            try:
                count = int(reconcile(since_utc) or 0)
                if count:
                    self.logger.info(
                        "Live execution history reconciled | strategy=%s " "events=%s since_utc=%s",
                        pipeline.spec.strategy_id,
                        count,
                        since_utc.isoformat(),
                    )
            except Exception:
                self.logger.exception(
                    "Live execution history reconciliation failed | strategy=%s",
                    pipeline.spec.strategy_id,
                )

    def _record_live_cycle(
        self,
        pipeline: StrategyPipeline,
        predicted_row: pd.Series,
        market: MarketView,
        intent: TradeIntent,
        updated_at: datetime,
    ) -> None:
        """Update UI-only memory without affecting the trading path."""

        registry = getattr(self, "_live_registry", None)
        if registry is None:
            return
        try:
            registry.record_cycle(
                pipeline,
                predicted_row,
                market,
                intent,
                updated_at,
            )
        except Exception:
            self.logger.exception(
                "Live UI cycle recording failed | strategy=%s",
                pipeline.spec.strategy_id,
            )

    @staticmethod
    def _invalid_market_view(frame: Optional[pd.DataFrame]) -> MarketView:
        row: Mapping[str, Any] = {}
        if frame is not None and not frame.empty:
            row = frame.iloc[-1]
        last_close = _optional_float(row.get("close"), 0.0) or 0.0
        return MarketView(
            price=last_close,
            open=_optional_float(row.get("open")),
            high=_optional_float(row.get("high")),
            low=_optional_float(row.get("low")),
            close=last_close,
            signal=Signal.INVALID,
            pred_prob=1.0,
            expected_vol=_optional_float(row.get("expected_vol")),
            bars_to_close=_optional_float(
                row.get("bars_to_close"),
                math.inf,
            ),
        )

    def _process_closed_candle(
        self,
        group: FeedGroup,
        last_processed_candle_open_time_ms,
        candle_open_time_ms: int,
        received_monotonic: float | None = None,
    ) -> None:
        if received_monotonic is None:
            received_monotonic = time.monotonic()
        expected_open_time_ms = last_processed_candle_open_time_ms + group.interval_ms
        if candle_open_time_ms > expected_open_time_ms:
            missed_count = (candle_open_time_ms - expected_open_time_ms) // group.interval_ms
            self.logger.warning(
                "Closed-kline gap detected | symbol=%s interval=%s " "miss_count=%d last_processed_open_time_utc=%s " "new_candle_open_time_utc=%s",
                group.market_config.symbol,
                group.market_config.interval,
                missed_count,
                _format_utc_ms(last_processed_candle_open_time_ms),
                _format_utc_ms(candle_open_time_ms),
            )

        frame = group.feed.get_latest_data()
        if frame is not None and not frame.empty:
            frame = frame.loc[frame["open_time_ms_utc"] <= candle_open_time_ms].copy()
        if frame is None or frame.empty:
            self.logger.error(
                "Closed-kline event has no cached data | symbol=%s interval=%s " "candle_open_time_utc=%s",
                group.market_config.symbol,
                group.market_config.interval,
                _format_utc_ms(candle_open_time_ms),
            )
            self._dispatch_invalid_to_group(group, candle_open_time_ms, received_monotonic)
        else:
            if frame.empty or int(frame.iloc[-1]["open_time_ms_utc"]) != candle_open_time_ms:
                self.logger.error(
                    "Closed-kline event is absent from cache | symbol=%s interval=%s " "candle_open_time_utc=%s",
                    group.market_config.symbol,
                    group.market_config.interval,
                    _format_utc_ms(candle_open_time_ms),
                )
                self._dispatch_invalid_to_group(group, candle_open_time_ms, received_monotonic)
            else:
                trace_predictions: dict[str, pd.Series] = {}
                candle_open_time_utc = pd.Timestamp(candle_open_time_ms, unit="ms", tz="UTC").to_pydatetime()
                for pipeline in group.pipelines:
                    if not pipeline_can_trade(pipeline, received_monotonic):
                        continue
                    if self._skip_expired_market(pipeline, candle_open_time_utc, received_monotonic):
                        continue
                    with StageTiming(self.logger, "calculation", pipeline.spec.strategy_id,
                                     candle_open_time_utc, received_monotonic=received_monotonic) as timing:
                        try:
                            prepared = timing.call("prepare", _prepare_market_frame, frame, pipeline.spec.base_define)
                            features = timing.call("features", pipeline.feature_factory.generate, prepared)
                            predicted = timing.call("inference", self._predict, pipeline, features)
                            latest_prediction = predicted.iloc[-1]
                            trace_predictions[pipeline.spec.strategy_id] = latest_prediction.copy()
                            if self._prediction_callback is not None:
                                timing.call("prediction_callback", self._prediction_callback, pipeline, candle_open_time_ms, latest_prediction.copy())
                            market = timing.call("market_view", _market_view, predicted)
                        except Exception:
                            timing.outcome = "invalid"
                            self.logger.exception(
                                "Market preparation failed; dispatching INVALID | strategy_id=%s hash=%s symbol=%s",
                                pipeline.spec.strategy_id,
                                pipeline.spec.hash_id,
                                pipeline.spec.base_define.symbol,
                            )
                            try:
                                market = self._invalid_market_view(frame)
                                latest_prediction = pd.Series({"pred": Signal.INVALID.value})
                            except Exception:
                                self.logger.exception(
                                    "Invalid market preparation failed; skipping candle | strategy_id=%s hash=%s symbol=%s",
                                    pipeline.spec.strategy_id,
                                    pipeline.spec.hash_id,
                                    pipeline.spec.base_define.symbol,
                                )
                                continue

                    self._submit_strategy(
                        pipeline, market, latest_prediction, candle_open_time_utc,
                        received_monotonic,
                    )
                self._record_prediction_trace(
                    "record_live",
                    group,
                    frame.iloc[-1].copy(),
                    trace_predictions,
                )

    def _process_event(self, event: RunnerEvent) -> bool:
        # All feature generation and inference stays on one serial path.
        with self._calculation_lock:
            if self._closed:
                return False
            with StageTiming(self.logger, "event", event.group.market_config.symbol,
                             pd.Timestamp(event.timestamp_ms, unit="ms", tz="UTC"),
                             received_monotonic=event.received_monotonic) as timing:
                processed = self._process_event_serial(event)
                timing.outcome = "completed" if processed else "stale"
                return processed

    def _process_event_serial(self, event: RunnerEvent) -> bool:
        with event.group.lock:
            last_processed_candle_open_time_ms = event.group.last_processed_candle_open_time_ms
            if last_processed_candle_open_time_ms is not None and event.timestamp_ms <= last_processed_candle_open_time_ms:
                self.logger.warning(
                    "Stale runner event ignored | type=%s symbol=%s interval=%s " "last_processed_open_time_utc=%s received_open_time_utc=%s",
                    event.e_type.name,
                    event.group.market_config.symbol,
                    event.group.market_config.interval,
                    _format_utc_ms(last_processed_candle_open_time_ms),
                    _format_utc_ms(event.timestamp_ms),
                )
                return False
            event.group.last_processed_candle_open_time_ms = event.timestamp_ms

        if event.e_type == RunnerEventType.CLOSED_CANDLE:
            self.logger.debug("")
            self._process_closed_candle(
                event.group,
                last_processed_candle_open_time_ms,
                event.timestamp_ms,
                event.received_monotonic,
            )
        elif event.e_type == RunnerEventType.DATA_CHECK:
            self._dispatch_invalid_to_group(
                event.group,
                event.timestamp_ms,
                event.received_monotonic,
            )
        else:
            raise ValueError(f"Unsupported runner event type: {event.e_type!r}")
        return True

    def process_pending_events(self) -> int:
        """Process every event currently queued without blocking."""
        if self._closed:
            raise RuntimeError("LiveRunner is already closed")
        processed_count = 0
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return processed_count
            if event is None:
                return processed_count
            if self._process_event(event):
                processed_count += 1

    def request_stop(self) -> None:
        """Wake the main loop so it can shut down without an interrupt."""
        self._stop_requested.set()
        self._events.put(None)

    def _read_exit_commands(self, stopped: threading.Event) -> None:
        """Read complete terminal commands without taking over signal handling."""
        try:
            while not stopped.is_set():
                readable, _, _ = select.select([sys.stdin], [], [], 0.2)
                if not readable:
                    continue
                command = sys.stdin.readline()
                if not command:
                    return
                if command.strip().casefold() in {"q", "quit", "exit"}:
                    self.logger.info("Terminal exit requested; waiting for active tasks and cleanup")
                    self.request_stop()
                    return
        except (OSError, ValueError):
            self.logger.exception("Terminal exit input unavailable; use Ctrl+C to stop")

    def run_forever(self) -> None:
        terminal_stopped = threading.Event()
        terminal_thread = None
        try:
            self.initialize()
            for manager in self._crypto_accounts:
                if manager.bnb:
                    manager.bnb.register_idle_tasks(self._idle_scheduler)
            if self._daily_history is not None:
                self._daily_history.start(self._idle_scheduler)
            if self._backup_reminder is not None:
                self._idle_scheduler.add("backup-reminder", self._backup_reminder.run)
            self._idle_scheduler.start()
            self.logger.info("Live runner started")
            if sys.stdin is not None and sys.stdin.isatty() and os.name != "nt":
                terminal_thread = threading.Thread(
                    target=self._read_exit_commands, args=(terminal_stopped,),
                    name="live-runner-terminal", daemon=True,
                )
                terminal_thread.start()
                self.logger.info("Type q, quit or exit followed by Enter to shut down gracefully")
            while True:
                if self._closed or self._stop_requested.is_set():
                    return
                try:
                    event = self._events.get(
                        timeout=(self._data_check_timer_max_cycle_ms // 1000 + 1),
                    )
                    if event is None or self._stop_requested.is_set():
                        return
                    self.logger.info(
                        "Runner event received | group=%s type=%s time_utc=%s",
                        event.group.name,
                        event.e_type.name,
                        _format_utc_ms(event.timestamp_ms),
                    )
                    self._process_event(event)
                except queue.Empty:
                    pass
                if self._events.empty():
                    self._idle_scheduler.notify()

        except KeyboardInterrupt:
            self.logger.info("Live runner stopped by user")
        finally:
            terminal_stopped.set()
            if terminal_thread is not None:
                terminal_thread.join(timeout=1.0)
            self.close()
            self.logger.info("Live runner shutdown complete")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "_handoff_thread", None):
            self._stop_requested.set()
            self._handoff_thread.join()
        market_schedule_thread = getattr(self, "_market_schedule_thread", None)
        if market_schedule_thread is not None:
            self._market_schedule_stop.set()
            market_schedule_thread.join()
        scheduler = getattr(self, "_idle_scheduler", None)
        if scheduler is not None:
            scheduler.close()
        payout_reminder = getattr(self, "_payout_reminder", None)
        if payout_reminder is not None:
            payout_reminder.close()
        daily_history = getattr(self, "_daily_history", None)
        if daily_history is not None:
            daily_history.close()
        if self.data_check_timer is not None:
            self.data_check_timer.cancel()
            self.data_check_timer = None
        # Finish calculations and active orders before closing shared resources.
        with self._calculation_lock:
            self._account_execution.close()
            for pipeline in self.strategy_pipelines:
                if pipeline.market_close_retry is not None:
                    pipeline.market_close_retry.cancel()
        if getattr(self, "_monitoring_service", None) is not None:
            try:
                self._monitoring_service.stop()
            except Exception:
                self.logger.exception("Live monitoring shutdown failed")
            self._monitoring_service = None
        if getattr(self, "_prediction_trace", None) is not None:
            try:
                self._prediction_trace.close()
            except Exception:
                self.logger.exception("Live prediction trace shutdown failed")
            self._prediction_trace = None
        for pipeline in self.strategy_pipelines:
            try:
                if pipeline.strategy is not None:
                    pipeline.strategy.finalize()
            except Exception:
                self.logger.exception(
                    "Strategy finalization failed: %s",
                    pipeline.spec.strategy_id,
                )

        for manager in getattr(self, "_crypto_accounts", ()):
            manager.close()
        closed = set()
        venues = [p.venue for p in self.strategy_pipelines] + getattr(self, "_extra_adapters", [])
        for manager in getattr(self, "_crypto_accounts", ()):
            venues.extend(manager.venues.values())
        for venue in venues:
            if isinstance(venue, LogicalVenue):
                venue = venue.adapter
            if id(venue) in closed:
                continue
            closed.add(id(venue))
            shutdown = getattr(venue, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    self.logger.exception(
                        "Venue shutdown failed: %s", type(venue).__name__,
                    )

        for connection_key, connection in getattr(
            self,
            "_ctrader_connections",
            {},
        ).items():
            try:
                connection.shutdown()
            except Exception:
                self.logger.exception(
                    "cTrader connection shutdown failed | credentials=%s environment=%s",
                    *connection_key,
                )
        self._ctrader_connections.clear()

        self._failure_notifications.close()

        if getattr(self, "_execution_trace", None) is not None:
            try:
                self._execution_trace.close()
            except Exception:
                self.logger.exception("Live execution trace shutdown failed")
            self._execution_trace = None

        for feed_group in self.feed_groups:
            shutdown = getattr(feed_group.feed, "shutdown", None)
            if not callable(shutdown):
                shutdown = getattr(feed_group.feed, "close", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    self.logger.exception(
                        "Live feed shutdown failed: %s",
                        feed_group.market_config,
                    )
        if getattr(self, "_output_lease", None) is not None:
            self._output_lease.close()
            self._output_lease = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple live strategies")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "../../LiveTrading/live_config.json"),
        help="Path to the live strategy JSON configuration",
    )
    parser.add_argument(
        "--publish-url",
        default=None,
        help="Override monitoring.publish_url from the live configuration",
    )
    parser.add_argument(
        "--runner-id",
        default=None,
        help="Override the runner ID used for monitoring and output paths",
    )
    args = parser.parse_args()

    runner_id, runner_output_dir = load_live_runner_identity(
        args.config,
        runner_id=args.runner_id,
    )
    run_id = _new_live_run_id()
    output_dir = _live_run_output_dir(runner_output_dir, run_id)
    with OutputLease(output_dir) as lease:
        prepare_output(output_dir)
        log_dir = os.path.join(output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        logger, _ = common.setup_session_logger(
            log_file_path=os.path.join(log_dir, "session.log"),
            console_level=logging.INFO,
        )
        logger.info("Live runner session started | run_id=%s", run_id)
        logging.getLogger("urllib3").setLevel(logging.INFO)
        logging.getLogger("websocket").setLevel(logging.INFO)
        logger.info(
            "Live runner output directory | runner_id=%s path=%s",
            runner_id,
            output_dir,
        )
        configuration = load_live_runner_configuration(
            args.config,
            publish_url=args.publish_url,
            runner_id=runner_id,
            run_id=run_id,
        )
        runner = LiveRunner.from_configuration(configuration, logger=logger, output_lease=lease)
        try:
            runner.run_forever()
        finally:
            runner.close()


if __name__ == "__main__":
    main()
