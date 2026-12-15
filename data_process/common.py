from enum import IntEnum, Enum
from functools import lru_cache
from dataclasses import dataclass
import hashlib, logging, math, re, git
import pandas as pd
import numpy as np
import os, colorlog, logging, json, platform
from dataclasses import asdict, is_dataclass, fields, replace
from typing import Literal, Optional, Union
from datetime import datetime
from data_process.utils import *


class Signal(IntEnum):
    INVALID = -2
    NEGATIVE = -1
    NEUTRAL = 0
    POSITIVE = 1


# Volatility multiplier guidance (typically 0.5 ~ 1.0)
"""
Multiplier, sigma threshold, interpretation
VOL_MULTIPLIER=1.0, 1σ, ~31.8% of price moves exceed this threshold (two tails).
VOL_MULTIPLIER=0.5, 0.5σ, ~61.7% of price moves exceed this threshold; moderate signal frequency.
VOL_MULTIPLIER=1.5, 1.5σ, only ~13.4% of price moves exceed this threshold.
VOL_MULTIPLIER=2.0, 2σ, only ~4.6% of price moves exceed this threshold.
"""
DATA_PROCESS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.environ.get(
    "FINANCIAL_ML_ORIGINAL_PROJECT_DIR",
    os.path.dirname(DATA_PROCESS_DIR),
)
TEMPORARY_DIR = os.path.join(PROJECT_DIR, "output")
if platform.system().lower() != "windows":
    os.makedirs("/dev/shm/quant", exist_ok=True)
    if not os.path.islink(TEMPORARY_DIR):
        os.symlink("/dev/shm/quant", TEMPORARY_DIR)  # Linux/Ubuntu: map temporary output to shared memory
else:
    os.makedirs(TEMPORARY_DIR, exist_ok=True)
PERSISTENCE_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "quant_output")
os.makedirs(PERSISTENCE_DIR, exist_ok=True)
DATA_OUT_DIR = os.path.join(TEMPORARY_DIR, "data")
os.makedirs(DATA_OUT_DIR, exist_ok=True)


@dataclass
class MarketDataSourceConfig:
    """Market-data sources sharing a market, interval, and trading type."""

    market_category: str = "Cryptocurrency"  # cryptocurrency / Stock / Forex
    data_source: str = "binance_public_data"  # binance / yahoo / dukascopy
    symbols: tuple[str, ...] | list[str] = ("DOGEUSDT",)
    interval: str = "30m"
    trading_type: str = "um"  # spot  / um(USDT-M Futures) / cm    (Coin-M Futures)

    def __post_init__(self):
        if not isinstance(self.symbols, (tuple, list)) or not self.symbols:
            raise ValueError("symbols must be a nonempty tuple or list")
        if any(not isinstance(symbol, str) or not symbol.strip() for symbol in self.symbols):
            raise ValueError("symbols must contain nonempty strings")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be unique")
        self.symbols = tuple(self.symbols)

    @property
    def symbol(self) -> str:
        if len(self.symbols) != 1:
            raise ValueError("A single symbol is required for this operation")
        return self.symbols[0]


@dataclass
class BaseDefine(MarketDataSourceConfig):
    # label
    label_type: str = "FTHL"  # FTHL / TBM / TBM_TREND / BBM
    # model / data
    vol_ewma_span: int = 20
    vol_method: Literal["ewma", "hybrid"] = "ewma"
    vol_sma_window: int = 2688
    predict_num: int = 32
    # risk / vol
    vol_multiplier_long: float = 1.7
    stop_multiplier_rate_long: Optional[float] = None
    vol_multiplier_short: float = 1.7
    stop_multiplier_rate_short: Optional[float] = None
    tbm_take_profit_price: Optional[Literal["close", "high_low"]] = None
    min_expected_move_pct: float = 0.01
    version: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if self.vol_method not in ("ewma", "hybrid"):
            raise ValueError("vol_method must be 'ewma' or 'hybrid'")
        if not isinstance(self.vol_ewma_span, int) or self.vol_ewma_span <= 0:
            raise ValueError("vol_ewma_span must be a positive integer")
        if not isinstance(self.vol_sma_window, int) or self.vol_sma_window <= 0:
            raise ValueError("vol_sma_window must be a positive integer")
        if self.label_type == "PURE_BINARY":
            raise ValueError("PURE_BINARY requires PureBinaryDefine")


@dataclass
class PureBinaryDefine(MarketDataSourceConfig):
    """Symmetric first-hit labels without volatility or prediction-window settings."""

    label_type: Literal["PURE_BINARY"] = "PURE_BINARY"
    pure_binary_threshold_pct: float = 0.01  # Fractional return: 0.01 means 1% on both sides.
    version: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if self.label_type != "PURE_BINARY":
            raise ValueError("PureBinaryDefine only supports PURE_BINARY")


@dataclass(frozen=True)
class MartingaleLabelParams:
    side: int = 1
    step_pct: float = 0.01
    initial_take_profit_pct: float = 0.01

    def __post_init__(self):
        if self.side not in (1, -1):
            raise ValueError("side must be 1 or -1")
        if not np.isfinite(self.step_pct) or not 0 < self.step_pct < 1:
            raise ValueError("step_pct must be in (0, 1)")
        if not np.isfinite(self.initial_take_profit_pct) or self.initial_take_profit_pct <= 0:
            raise ValueError("initial_take_profit_pct must be positive")
        if min(self.layer_price(1., 9), self.target_price(1., 0)) <= 0:
            raise ValueError("All grid and target prices must be positive")

    def layer_price(self, entry, addition):
        if not 0 <= addition <= 9:
            raise ValueError("addition must be between 0 and 9")
        if addition == 0:
            return entry
        a, b = 1, 2
        for _ in range(1, addition):
            a, b = b, a + b
        return entry * (1 - self.side * self.step_pct * a)

    def target_price(self, entry, additions):
        return (entry * (1 + self.side * self.initial_take_profit_pct)
                if additions == 0 else self.layer_price(entry, additions - 1))


@dataclass
class MartingaleDefine(MarketDataSourceConfig):
    label_type: Literal["MARTINGALE"] = "MARTINGALE"
    side: int = 1
    step_pct: float = 0.01
    initial_take_profit_pct: float = 0.01
    intrabar_interval: Optional[str] = None
    version: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.label_type != "MARTINGALE":
            raise ValueError("MartingaleDefine only supports MARTINGALE")
        self.price_params()

    def price_params(self):
        return MartingaleLabelParams(self.side, self.step_pct, self.initial_take_profit_pct)

    def resolve_tbm_intrabar_interval(self):
        return self.intrabar_interval or ("1m" if get_interval_ms(self.interval) > 60000 else None)


PreparationConfig = Union[BaseDefine, PureBinaryDefine, MartingaleDefine]


def preparation_config_from_dict(parameters: dict) -> PreparationConfig:
    """Restore the preparation type identified by its serialized label type."""
    config_type = {"PURE_BINARY": PureBinaryDefine, "MARTINGALE": MartingaleDefine}.get(parameters.get("label_type"), BaseDefine)
    return config_type(**parameters)


vol_multiplier = 1.8
stop_multiplier_rate = 0.4
DOGE_1m = BaseDefine(
    market_category="Cryptocurrency",
    data_source="binance_public_data",
    symbols=("DOGEUSDT",),
    interval="1m",
    trading_type="um",
    label_type="FTHL",
    predict_num=16,
    vol_ewma_span=80,
    vol_multiplier_long=vol_multiplier,
    stop_multiplier_rate_long=stop_multiplier_rate,
    vol_multiplier_short=vol_multiplier,
    stop_multiplier_rate_short=stop_multiplier_rate,
)
DOGE_5m = replace(
    DOGE_1m,
    interval="5m",
)
DOGE_15m = replace(
    DOGE_1m,
    interval="15m",
)
DOGE_30m = replace(
    DOGE_1m,
    interval="30m",
)
DOGE_1h = replace(
    DOGE_1m,
    interval="1h",
)
DOGE_AAVE_15m_TBM = BaseDefine(
    market_category="Cryptocurrency",
    data_source="binance_public_data",
    symbols=("DOGEUSDT", "AAVEUSDT"),
    interval="15m",
    trading_type="um",
    label_type="TBM",
    predict_num=32,
    vol_ewma_span=20,
    vol_multiplier_long=1.7,
    stop_multiplier_rate_long=None,
    vol_multiplier_short=1.7,
    stop_multiplier_rate_short=None,
)

XLM_30m = BaseDefine(
    market_category="Cryptocurrency",
    data_source="binance_public_data",
    symbols=("XLMUSDT",),
    interval="30m",
    trading_type="um",
    label_type="FTHL",
    predict_num=16,
    vol_ewma_span=80,
    vol_multiplier_long=1.7,
    stop_multiplier_rate_long=None,
    vol_multiplier_short=1.7,
    stop_multiplier_rate_short=None,
)
XAU_15m = BaseDefine(
    market_category="Forex",
    data_source="dukascopy",
    symbols=("XAUUSD",),
    interval="15m",
    trading_type="spot",
    label_type="FTHL",
    vol_ewma_span=80,
    predict_num=16,
    vol_multiplier_long=1.7,
    stop_multiplier_rate_long=None,
    vol_multiplier_short=1.7,
    stop_multiplier_rate_short=None,
)

log_level = logging.INFO

PROJECT_DATA_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "QuantData")


def market_data_path(
    source: MarketDataSourceConfig,
    root_dir: Optional[str] = None,
    *,
    symbol: Optional[str] = None,
) -> str:
    """Resolve the canonical raw CSV path for a market data source."""
    root_dir = PROJECT_DATA_DIR if root_dir is None else root_dir
    return os.path.join(
        root_dir,
        source.market_category,
        source.data_source,
        source.trading_type,
        f"{source.symbol if symbol is None else symbol}_{source.interval}.csv",
    )


train_data_path = os.path.join(DATA_OUT_DIR, "train_data.csv")
test_data_path = os.path.join(DATA_OUT_DIR, "test_data.csv")
data_config_path = os.path.join(DATA_OUT_DIR, "data_config_meta.json")
TRAIN_OUT_DIR = os.path.join(TEMPORARY_DIR, "train")
os.makedirs(TRAIN_OUT_DIR, exist_ok=True)
EXPERIMENT_DIR = os.path.join(PROJECT_DATA_DIR, "experiment")
os.makedirs(EXPERIMENT_DIR, exist_ok=True)

CONF_DF = "to_feather"  # /'to_feather'/'to_csv'


# ---------- Per-directory read/write (for batch multiprocessing: each preparation uses its own directory) ----------
def _data_path_in_dir(base_dir: str, name: str) -> str:
    return os.path.join(base_dir, name)

    # return os.path.join('/home/chao/work/Quant/data_process/label_viewer/public', name)


def save_train_df_to_dir(df: pd.DataFrame, base_dir: str) -> None:
    os.makedirs(base_dir, exist_ok=True)
    path = _data_path_in_dir(base_dir, "train_data.csv" if CONF_DF == "to_csv" else "train_data.feather")
    if os.path.exists(path):
        os.remove(path)
    if CONF_DF == "to_csv":
        df.to_csv(path, index=False, encoding="utf-8")
    else:
        df.columns = df.columns.astype(str)
        df.to_feather(path)


def save_test_df_to_dir(df: pd.DataFrame, base_dir: str) -> None:
    os.makedirs(base_dir, exist_ok=True)
    path = _data_path_in_dir(base_dir, "test_data.csv" if CONF_DF == "to_csv" else "test_data.feather")
    if os.path.exists(path):
        os.remove(path)
    if CONF_DF == "to_csv":
        df.to_csv(path, index=False, encoding="utf-8")
    else:
        df.columns = df.columns.astype(str)
        df.to_feather(path)


def load_train_df_from_dir(base_dir: str) -> pd.DataFrame:
    path = _data_path_in_dir(base_dir, "train_data.csv" if CONF_DF == "to_csv" else "train_data.feather")
    if CONF_DF == "to_csv":
        return pd.read_csv(path, encoding="utf-8")
    return pd.read_feather(path)


def load_test_df_from_dir(base_dir: str) -> pd.DataFrame:
    path = _data_path_in_dir(base_dir, "test_data.csv" if CONF_DF == "to_csv" else "test_data.feather")
    if CONF_DF == "to_csv":
        return pd.read_csv(path, encoding="utf-8")
    return pd.read_feather(path)


def get_data_config_path_in_dir(base_dir: str) -> str:
    return _data_path_in_dir(base_dir, "data_config_meta.json")


DATA_MANIFEST_FILENAME = "data_manifest.json"


def get_data_manifest_path_in_dir(base_dir: str) -> str:
    return _data_path_in_dir(base_dir, DATA_MANIFEST_FILENAME)


def get_train_data_path_in_dir(base_dir: str) -> str:
    return _data_path_in_dir(
        base_dir,
        "train_data.csv" if CONF_DF == "to_csv" else "train_data.feather",
    )


def get_test_data_path_in_dir(base_dir: str) -> str:
    return _data_path_in_dir(
        base_dir,
        "test_data.csv" if CONF_DF == "to_csv" else "test_data.feather",
    )


def sha256_file(path: str, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def data_manifest_id(payload: dict) -> str:
    canonical = json.dumps(
        json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_data_manifest_from_dir(base_dir: str) -> dict:
    """Load provenance recorded by preparation without validating its contents."""
    manifest_path = get_data_manifest_path_in_dir(base_dir)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_pre_params_from_dir(base_dir: str) -> PreparationConfig:
    """Load interval settings from data_config_meta.json under base_dir (no global paths; multiprocessing-friendly)."""
    config_path = get_data_config_path_in_dir(base_dir)
    if not os.path.exists(config_path):
        raise RuntimeError(f"❌ Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        para = preparation_config_from_dict(meta)
    return para


# for Forex
def add_bars_to_gap(
    df,
    interval_ms,
    time_col="open_time_ms_utc",
    col_name="bars_to_close",
):
    df = df.sort_values(time_col).reset_index(drop=True).copy()

    t = df[time_col].to_numpy(np.int64)
    n = len(df)

    if n == 0:
        df[col_name] = np.array([], dtype=float)
        return df

    # 1. Turn it into a time series numbered by interval
    time_seq = t // interval_ms

    # 2. A difference other than 1 between neighbours means a gap follows the current bar
    gap_after = np.zeros(n, dtype=bool)
    gap_after[:-1] = np.diff(time_seq) != 1

    # 3. Find the closest gap bar index after every position
    idx = np.arange(n)
    gap_idx_marker = np.where(gap_after, idx, np.inf)

    next_gap_idx = np.minimum.accumulate(gap_idx_marker[::-1])[::-1]

    # 4. Distance from the current bar to the gap bar; the gap bar itself is 1
    bars_to_close = next_gap_idx - idx + 1

    df[col_name] = bars_to_close

    return df


def attch_open_time_sn(para: MarketDataSourceConfig, df):
    interval_ms = get_interval_ms(para.interval)
    if para.market_category == "Forex":
        df = add_bars_to_gap(df, interval_ms)
        df["open_time_sn"] = np.arange(len(df), dtype=np.int64)
    else:
        df["bars_to_close"] = np.inf
        df["open_time_sn"] = df["open_time_ms_utc"] // interval_ms
    return df


def calculate_thresholds(df, para=BaseDefine, **kwargs):
    """
    Compute thresholds from RS variance using EWMA or an equal-weight hybrid.

    Hybrid averages EWMA and SMA variances before taking the square root.
    A complete SMA window is required; unavailable history is never filled.
    """

    required_cols = ["open", "high", "low", "close"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"

    # ===== 1️⃣ Rogers–Satchell single-period variance =====
    log_ho = np.log(df["high"] / df["open"])
    log_hc = np.log(df["high"] / df["close"])
    log_lo = np.log(df["low"] / df["open"])
    log_lc = np.log(df["low"] / df["close"])

    rs_var = log_hc * log_ho + log_lc * log_lo

    # Guard against tiny negatives due to numeric errors (variance should be non-negative)
    rs_var = rs_var.clip(lower=0)

    # Smooth variance using only observations through the current candle.
    span = para.vol_ewma_span
    if para.vol_method == "hybrid":
        ewma_var = rs_var.ewm(span=span, adjust=False, min_periods=span).mean()
        sma_var = rs_var.rolling(
            para.vol_sma_window, min_periods=para.vol_sma_window,
        ).mean()
        expected_var = 0.5 * ewma_var + 0.5 * sma_var
    elif para.vol_method == "ewma":
        expected_var = rs_var.ewm(span=span, adjust=False).mean()
    else:
        raise ValueError(f"Unsupported volatility method: {para.vol_method!r}")
    # Sqrt -> volatility
    expected_vol = np.sqrt(expected_var)
    # ===== 3️⃣ Save the current one-bar expected volatility =====
    df["expected_vol"] = expected_vol

    # ===== 4️⃣ Asymmetric thresholds =====
    df["threshold_long"] = expected_vol * para.vol_multiplier_long
    df["threshold_short"] = expected_vol * para.vol_multiplier_short

    if para.stop_multiplier_rate_long is not None:
        df["stop_threshold_long"] = df["threshold_long"] * para.stop_multiplier_rate_long
    else:
        df["stop_threshold_long"] = np.inf

    if para.stop_multiplier_rate_short is not None:
        df["stop_threshold_short"] = df["threshold_short"] * para.stop_multiplier_rate_short
    else:
        df["stop_threshold_short"] = np.inf

    return df


def clean_data_quality_auto(df: pd.DataFrame, logger) -> pd.DataFrame:
    logger.info("Starting automated data quality scan...")
    initial_count = len(df)
    na_rows = df.isna().any(axis=1).sum()
    if na_rows > 0:
        logger.warning(f"Detected {na_rows} rows containing NaN values; dropping them.")

    zero_check_cols = [col for col in ["open", "close", "high", "low"] if col in df.columns]
    if zero_check_cols:
        zero_mask = (df[zero_check_cols] == 0).any(axis=1)
        zero_rows = zero_mask.sum()
    else:
        zero_mask = pd.Series(False, index=df.index)
        zero_rows = 0
        logger.warning("OHLC columns not found; skipping zero-value check.")

    if zero_rows > 0:
        zero_stats = (df[zero_check_cols] == 0).sum()
        logger.warning(f"Detected {zero_rows} rows containing zero values in OHLC columns {zero_check_cols}. " f"Distribution:\n{zero_stats[zero_stats > 0]}")

    condition = df.isna().any(axis=1) | zero_mask
    df_cleaned = df[~condition].copy()
    df_cleaned.reset_index(drop=True, inplace=True)

    final_count = len(df_cleaned)
    dropped_count = initial_count - final_count

    if dropped_count > 0:
        logger.info(f"✅ Cleaning done: {initial_count} rows -> {final_count} rows (dropped {dropped_count})")
    else:
        logger.info("✅ Scan complete: no NaN or zero values found.")

    return df_cleaned


def float_range(start, end, step):
    values = []
    v = start
    eps = step / 10
    while v <= end + eps:
        values.append(round(v, 10))
        v += step
    return values


@lru_cache(maxsize=1)
def load_interval_ms(config_path=data_config_path):
    if not os.path.exists(config_path):
        raise RuntimeError(f"❌ Config file not found: {config_path}")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        interval_ms = meta.get("interval_ms")
        if interval_ms is None:
            raise RuntimeError("⚠️ Missing 'interval_ms' field in config file!")
        return interval_ms
    except Exception as e:
        raise RuntimeError(f"💥 Unexpected error while reading JSON: {e}")


def setup_session_logger(
    sub_folder: str = None, log_file_path=None, symbol: str = "", console_level: int = logging.INFO, file_level: int = logging.INFO
) -> tuple[logging.Logger, str]:
    if log_file_path == None:
        assert sub_folder != None
        log_dir = os.path.join(PERSISTENCE_DIR, "log", sub_folder)
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sym_str = f"_{symbol}" if symbol else ""
        log_filename = f"session{sym_str}_{timestamp}.log"
        log_file_path = os.path.join(log_dir, log_filename)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    if root_logger.handlers:
        root_logger.handlers = []
    log_format_console = "%(log_color)s%(asctime)s.%(msecs)03d-%(name)s-%(levelname)s- %(message)s"
    ch = logging.StreamHandler()
    ch.setLevel(console_level)
    color_formatter = colorlog.ColoredFormatter(
        log_format_console,
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "RECORD": "blue",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red,bg_yellow",
        },
    )
    ch.setFormatter(color_formatter)
    root_logger.addHandler(ch)
    fh = logging.FileHandler(log_file_path, encoding="utf-8")
    fh.setLevel(file_level)
    file_formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(file_formatter)
    root_logger.addHandler(fh)
    root_logger.info(f"Session Logger Initialized. Log file: {log_file_path}")

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    return root_logger, log_file_path


def get_interval_from_filename(path: str) -> str:
    """
    Extract interval string from a file path (e.g. ETHUSDT_3m.csv -> 3m).
    """
    filename = os.path.basename(path)
    # Match formats like 1s, 15s, 1m, 3m... 1M
    match = re.search(r"_(\d+[smhdwM])\.csv", filename)
    if match:
        return match.group(1)
    return "unknown"


def get_interval_ms(interval_str: str) -> int:
    """
    Convert an interval string to milliseconds.
    Supported: 1s, 15s, 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M
    """
    # Base units in milliseconds
    units = {
        "s": 1000,
        "m": 60 * 1000,
        "h": 60 * 60 * 1000,
        "d": 24 * 60 * 60 * 1000,
        "w": 7 * 24 * 60 * 60 * 1000,
        "M": 30 * 24 * 60 * 60 * 1000,  # Approximate month as 30 days
    }

    # Split number and unit via regex
    match = re.match(r"(\d+)([smhdwM])", interval_str)
    if not match:
        return 0

    value, unit = match.groups()
    return int(value) * units[unit]


def validate_kline_source(
    df: pd.DataFrame,
    interval_ms: int,
    *,
    source: str = "kline source",
    logger=None,
    allowed_missing_dates: Optional[list[str]] = None,
) -> dict:
    """Validate a non-overlapping K-line series, requiring continuity by default.

    The open-time sequence alone is not sufficient: a file can alternate hourly
    candles with half-hour candles while still having an apparently perfect 30m
    open-time cadence.  Therefore this validation also checks every candle's
    close time and adjacent time ranges.

    Aligned forward gaps intersecting explicitly allowed UTC dates are accepted.
    Other gaps and structural errors remain invalid.

    Returns a small validation summary.  Raises ``ValueError`` on any structural
    or OHLC error so callers do not continue with contaminated market data.
    """
    required_columns = {
        "open_time_ms_utc",
        "close_time_ms_utc",
        "open",
        "high",
        "low",
        "close",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"K-line validation failed for {source}: missing columns {missing_columns}")
    if not isinstance(interval_ms, (int, np.integer)) or interval_ms <= 0:
        raise ValueError(f"Invalid K-line interval_ms for {source}: {interval_ms!r}")
    if df.empty:
        raise ValueError(f"K-line validation failed for {source}: data is empty")

    def format_utc_ms(value: int) -> str:
        return pd.to_datetime(value, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")

    open_time = pd.to_numeric(df["open_time_ms_utc"], errors="coerce")
    close_time = pd.to_numeric(df["close_time_ms_utc"], errors="coerce")
    invalid_timestamp = open_time.isna() | close_time.isna() | (open_time % 1 != 0) | (close_time % 1 != 0)

    errors = []
    samples = []
    invalid_timestamp_count = int(invalid_timestamp.sum())
    if invalid_timestamp_count:
        errors.append(f"invalid timestamps={invalid_timestamp_count}")
        samples.extend(
            f"row={idx} open_time={df.at[idx, 'open_time_ms_utc']!r} " f"close_time={df.at[idx, 'close_time_ms_utc']!r}"
            for idx in df.index[invalid_timestamp][:3]
        )

    summary = {
        "source": source,
        "row_count": int(len(df)),
        "interval_ms": int(interval_ms),
        "invalid_timestamp_count": invalid_timestamp_count,
        "duplicate_open_time_count": 0,
        "out_of_order_count": 0,
        "unexpected_spacing_count": 0,
        "missing_candle_count": 0,
        "allowed_gap_count": 0,
        "invalid_duration_count": 0,
        "overlap_count": 0,
        "invalid_ohlc_count": 0,
    }

    if not invalid_timestamp_count:
        open_time = open_time.astype("int64")
        close_time = close_time.astype("int64")
        delta = open_time.diff()

        duplicate_mask = open_time.duplicated(keep=False)
        out_of_order_mask = delta < 0
        spacing_mask = delta.notna() & (delta != interval_ms)
        forward_gap_mask = delta > interval_ms
        aligned_gap_mask = forward_gap_mask & (delta % interval_ms == 0)
        allowed_gap_mask = pd.Series(False, index=df.index)
        if allowed_missing_dates:
            day_ms = 86_400_000
            allowed_days = np.array(sorted({
                int(pd.Timestamp(day, tz="UTC").timestamp() * 1000) // day_ms
                for day in allowed_missing_dates
            }), dtype="int64")
            for idx in df.index[aligned_gap_mask]:
                first_missing_day = (int(open_time.loc[idx] - delta.loc[idx]) + interval_ms) // day_ms
                last_missing_day = (int(open_time.loc[idx]) - interval_ms) // day_ms
                pos = int(np.searchsorted(allowed_days, first_missing_day))
                if pos < len(allowed_days) and allowed_days[pos] <= last_missing_day:
                    allowed_gap_mask.loc[idx] = True
            spacing_mask &= ~allowed_gap_mask
        duration = close_time - open_time + 1
        invalid_duration_mask = duration != interval_ms
        overlap_mask = open_time.iloc[1:].to_numpy() <= close_time.iloc[:-1].to_numpy()

        summary["duplicate_open_time_count"] = int(duplicate_mask.sum())
        summary["out_of_order_count"] = int(out_of_order_mask.sum())
        summary["unexpected_spacing_count"] = int(spacing_mask.sum())
        summary["missing_candle_count"] = int(((delta.loc[aligned_gap_mask] // interval_ms) - 1).sum())
        summary["allowed_gap_count"] = int(allowed_gap_mask.sum())
        summary["invalid_duration_count"] = int(invalid_duration_mask.sum())
        summary["overlap_count"] = int(overlap_mask.sum())

        if summary["duplicate_open_time_count"]:
            errors.append(f"duplicate open times={summary['duplicate_open_time_count']}")
        if summary["out_of_order_count"]:
            errors.append(f"out-of-order rows={summary['out_of_order_count']}")
        if summary["unexpected_spacing_count"]:
            errors.append("unexpected open-time spacing=" f"{summary['unexpected_spacing_count']} " f"(missing candles={summary['missing_candle_count']})")
            for idx in df.index[spacing_mask][:3]:
                pos = df.index.get_loc(idx)
                previous_open = int(open_time.iloc[pos - 1])
                current_open = int(open_time.iloc[pos])
                delta_ms = int(delta.iloc[pos])
                if delta_ms > interval_ms and delta_ms % interval_ms == 0:
                    missing_count = delta_ms // interval_ms - 1
                    first_missing = previous_open + interval_ms
                    last_missing = current_open - interval_ms
                    gap_detail = f"missing_range={format_utc_ms(first_missing)} -> " f"{format_utc_ms(last_missing)} " f"missing_count={missing_count}"
                else:
                    gap_detail = "missing_range=unaligned_spacing"
                samples.append(
                    f"rows={df.index[pos - 1]}->{idx} "
                    f"previous_open={format_utc_ms(previous_open)} ({previous_open}) "
                    f"current_open={format_utc_ms(current_open)} ({current_open}) "
                    f"{gap_detail} delta_ms={delta_ms}"
                )
        if summary["invalid_duration_count"]:
            errors.append(f"invalid candle duration={summary['invalid_duration_count']}")
            for idx in df.index[invalid_duration_mask][:3]:
                samples.append(
                    f"row={idx} open_time={int(open_time.loc[idx])} " f"close_time={int(close_time.loc[idx])} " f"duration_ms={int(duration.loc[idx])}"
                )
        if summary["overlap_count"]:
            errors.append(f"overlapping candles={summary['overlap_count']}")
            for pos in np.flatnonzero(overlap_mask)[:3]:
                samples.append(
                    f"rows={df.index[pos]}->{df.index[pos + 1]} " f"previous_close={int(close_time.iloc[pos])} " f"next_open={int(open_time.iloc[pos + 1])}"
                )

    ohlc = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    finite_ohlc = np.isfinite(ohlc.to_numpy()).all(axis=1)
    positive_ohlc = (ohlc > 0).all(axis=1).to_numpy()
    price_bounds = (
        (ohlc["high"] >= ohlc[["open", "close"]].max(axis=1)) & (ohlc["low"] <= ohlc[["open", "close"]].min(axis=1)) & (ohlc["high"] >= ohlc["low"])
    ).to_numpy()
    invalid_ohlc_mask = ~(finite_ohlc & positive_ohlc & price_bounds)
    summary["invalid_ohlc_count"] = int(invalid_ohlc_mask.sum())
    if summary["invalid_ohlc_count"]:
        errors.append(f"invalid OHLC rows={summary['invalid_ohlc_count']}")
        for pos in np.flatnonzero(invalid_ohlc_mask)[:3]:
            idx = df.index[pos]
            samples.append(f"row={idx} o={df.at[idx, 'open']!r} h={df.at[idx, 'high']!r} " f"l={df.at[idx, 'low']!r} c={df.at[idx, 'close']!r}")

    if errors:
        message = f"K-line validation failed for {source}: " + "; ".join(errors)
        if samples:
            message += ". Samples: " + " | ".join(samples[:6])
        if logger is not None:
            logger.error(message)
        raise ValueError(message)

    if logger is not None:
        logger.info(
            f"K-line validation passed: source={source}, rows={len(df)}, "
            f"interval_ms={interval_ms}, missing_candles={summary['missing_candle_count']}, "
            f"allowed_gaps={summary['allowed_gap_count']}, overlaps=0"
        )
    return summary


def git_revision(*, require_clean: bool = False) -> str:
    """Return the repository revision, optionally requiring an entirely clean tree."""
    snapshot_revision = os.environ.get("FINANCIAL_ML_SOURCE_REVISION")
    if snapshot_revision:
        return snapshot_revision
    repo = git.Repo(PROJECT_DIR)
    if require_clean and repo.is_dirty(untracked_files=True):
        status = repo.git.status("--short")
        raise RuntimeError(
            "Git working tree is not clean; commit or remove all staged, unstaged, " f"and untracked changes before starting an experiment:\n{status}"
        )
    return repo.head.object.hexsha


def build_dataclass(cls, data: dict):
    """
    Build a dataclass from a dict (supports nested dataclasses).
    """
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue

        val = data[f.name]

        # Nested dataclass
        if is_dataclass(f.type) and isinstance(val, dict):
            kwargs[f.name] = build_dataclass(f.type, val)
        else:
            kwargs[f.name] = val

    return cls(**kwargs)


def load_parameters(path, cls):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return build_dataclass(cls, data["strategy"])


def load_common_define(path, cls):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return build_dataclass(cls, data["common"])


def create_experiment_dir(base_dir, symbol, interval, now=None):
    """
    Create experiment directory:
        base_dir / SYMBOL_INTERVAL / YYYY-MM-DD / HH_MM_SS
    Returns the final experiment directory path.
    """
    now = now or datetime.now()

    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H_%M_%S")
    sym_interval_dir = f"{symbol}_{interval}"

    exp_dir = os.path.join(base_dir, sym_interval_dir, date_dir, time_dir)
    os.makedirs(exp_dir, exist_ok=True)

    return exp_dir


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())  # Optional but recommended
