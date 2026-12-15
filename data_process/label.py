"""Offline market labels, price-path resolution, and label diagnostics."""

import hashlib
import logging
import os
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit

from data_process.common import (
    BaseDefine,
    MarketDataSourceConfig,
    MartingaleDefine,
    MartingaleLabelParams,
    PureBinaryDefine,
    Signal,
    attch_open_time_sn,
    calculate_thresholds,
    get_interval_ms,
    market_data_path,
)


_SIGNAL_INVALID = int(Signal.INVALID)
_SIGNAL_NEGATIVE = int(Signal.NEGATIVE)
_SIGNAL_NEUTRAL = int(Signal.NEUTRAL)
_SIGNAL_POSITIVE = int(Signal.POSITIVE)


eps = 1e-8


@dataclass(frozen=True)
class MartingaleHit:
    addition: int
    index: int
    time: object
    price: float


@dataclass(frozen=True)
class MartingaleLabel:
    start_index: int
    start_time: object
    entry_price: float
    label: Optional[int]
    status: str
    max_additions: int
    exit_index: int
    exit_time: object
    exit_price: float
    hits: tuple
    path_source: str


def _martingale_valid_row(row):
    o, h, l, c = row[:4]
    return (all(np.isfinite(x) and x > 0 for x in (o, h, l, c))
            and h >= max(o, l, c) and l <= min(o, h, c))


class AggTradeResolver:
    """Read only Parquet row groups overlapping an ambiguous candle."""

    def __init__(self, main_interval_ms: int, fine_interval_ms: int, source=None):
        from collections import OrderedDict
        from pathlib import Path

        source = source or MarketDataSourceConfig()
        self.symbol = source.symbol
        self.directory = Path(market_data_path(source)).parent
        self.main_interval_ms = main_interval_ms
        self.fine_interval_ms = fine_interval_ms
        self.files = {}
        self.groups = OrderedDict()
        self.windows = OrderedDict()
        self.last_error = None

    def __call__(self, time_value, ohlc, is_fine: bool):
        import pyarrow.parquet as pq

        self.last_error = None
        moment = pd.Timestamp(time_value, unit="ms", tz="UTC") if isinstance(time_value, (int, np.integer)) else pd.Timestamp(time_value)
        start = moment.value // 1_000_000
        duration = self.fine_interval_ms if is_fine else self.main_interval_ms
        end = start + duration
        key = (start, end)
        if key in self.windows:
            self.windows.move_to_end(key)
            return self.windows[key]
        year = moment.year
        if year not in self.files:
            path = self.directory / f"{self.symbol}_aggTrades_{year}.parquet"
            if not path.is_file():
                self.files[year] = None
            else:
                parquet = pq.ParquetFile(path)
                column = parquet.schema_arrow.get_field_index("transact_time_ms_utc")
                ranges = []
                for index in range(parquet.num_row_groups):
                    stats = parquet.metadata.row_group(index).column(column).statistics
                    if stats is None or not stats.has_min_max:
                        raise ValueError(f"Missing timestamp statistics in {path}")
                    ranges.append((stats.min, stats.max))
                self.files[year] = (parquet, ranges)
        source = self.files[year]
        if source is None:
            self.last_error = "no_file"
            return None
        parquet, ranges = source
        parts = []
        for index, (minimum, maximum) in enumerate(ranges):
            if maximum < start or minimum >= end:
                continue
            group_key = (year, index)
            if group_key not in self.groups:
                table = parquet.read_row_group(index, columns=["transact_time_ms_utc", "price"])
                timestamps = table.column(0).to_numpy()
                prices = table.column(1).to_numpy().astype(np.float64)
                self.groups[group_key] = (timestamps, prices)
                if len(self.groups) > 2:
                    self.groups.popitem(last=False)
            self.groups.move_to_end(group_key)
            timestamps, prices = self.groups[group_key]
            left = np.searchsorted(timestamps, start, side="left")
            right = np.searchsorted(timestamps, end, side="left")
            if right > left:
                parts.append(prices[left:right])
        if not parts:
            self.last_error = "no_rows"
            return None
        prices = np.concatenate(parts)
        o, h, l, c = ohlc
        matched = np.allclose(
            (prices.max(), prices.min(), prices[-1]), (h, l, c), rtol=2e-4, atol=1e-12
        ) and l <= o <= h
        if not matched:
            self.last_error = "ohlc_mismatch"
            return None
        self.windows[key] = prices
        if len(self.windows) > 256:
            self.windows.popitem(last=False)
        return prices


def martingale_label(bars, start_index, params=MartingaleLabelParams(), path_policy="fixed"):
    """Pure close-entry price replay; addition nine terminates immediately.

    ``path_policy`` decides how a bar whose two orderings disagree is resolved:
    ``fixed`` keeps the historical single ordering, ``pessimistic`` replays both
    orderings at the finest available granularity and keeps the worse outcome,
    and ``strict`` returns an ``ambiguous`` status instead of labelling it.
    """
    entry = float(bars.close[start_index])
    exit_index = start_index
    source = set()

    def new_state():
        return {"additions": 0, "hits": [], "exit_price": entry}

    state = new_state()

    def result(status, current, label=None):
        return MartingaleLabel(start_index, bars.time[start_index], entry, label, status,
                               current["additions"], exit_index, bars.time[exit_index],
                               current["exit_price"], tuple(current["hits"]),
                               "+".join(sorted(source)) or "none")

    if not np.isfinite(entry) or entry <= 0:
        return result("invalid", state)

    def advance(current, price, index, time):
        target = params.target_price(entry, current["additions"])
        if params.side * (price - target) >= 0:
            current["exit_price"] = target
            return "take_profit"
        while current["additions"] < 9 and params.side * (
            price - params.layer_price(entry, current["additions"] + 1)
        ) <= 0:
            current["additions"] += 1
            current["hits"].append(MartingaleHit(current["additions"], index, time, price))
            if current["additions"] == 9:
                current["exit_price"] = price
                return "capped"
        return None

    def walk(current, row_values, index, time, alternate):
        o, h, l, c = row_values
        if params.side == 1:
            path = (o, h, l, c) if alternate else (o, l, h, c)
        else:
            path = (o, l, h, c) if alternate else (o, h, l, c)
        status = advance(current, o, index, time)
        if status:
            return status
        previous = o
        for endpoint in path[1:]:
            while previous != endpoint:
                target = params.target_price(entry, current["additions"])
                level = params.layer_price(entry, current["additions"] + 1)
                crossed = [x for x in (target, level)
                           if previous < x <= endpoint or endpoint <= x < previous]
                if not crossed:
                    break
                point = min(crossed, key=lambda x: abs(x - previous))
                status = advance(current, point, index, time)
                if status:
                    return status
                previous = point
            previous = endpoint
        current["exit_price"] = c
        return None

    def severity(status):
        return 3 if status == "capped" else 2 if status is None else 1

    def pick_worse(first, first_status, second, second_status):
        first_rank, second_rank = severity(first_status), severity(second_status)
        if first_rank != second_rank:
            return (first, first_status) if first_rank > second_rank else (second, second_status)
        if first["additions"] != second["additions"]:
            return (first, first_status) if first["additions"] > second["additions"] else (second, second_status)
        return (first, first_status)

    def branch(current):
        return {"additions": current["additions"], "hits": list(current["hits"]),
                "exit_price": current["exit_price"]}

    for index in range(start_index + 1, len(bars.close)):
        exit_index = index
        row = tuple(float(column[index]) for column in (bars.open, bars.high, bars.low, bars.close))
        if not _martingale_valid_row(row):
            return result("invalid", state)
        _, high, low, close = row
        target = params.target_price(entry, state["additions"])
        next_layer = params.layer_price(entry, state["additions"] + 1)
        favorable = high if params.side == 1 else low
        adverse = low if params.side == 1 else high
        # A matched intrabar OHLC may differ from the main bar within allclose tolerance.
        tolerance = 1e-12 + 1e-9 * max(abs(high), abs(low), abs(target), abs(next_layer))
        if (params.side * (favorable - target) < -tolerance
                and params.side * (adverse - next_layer) > tolerance):
            source.add("fixed_ohlc")
            state["exit_price"] = close
            continue
        finer = None if getattr(bars, "intrabar", None) is None else bars.intrabar[index]
        valid_finer = False
        if finer is not None and len(finer):
            finer = np.asarray(finer)
            valid_finer = (all(_martingale_valid_row(r) for r in finer)
                           and np.allclose([finer[0, 0], finer[:, 1].max(), finer[:, 2].min(), finer[-1, 3]], row,
                                           rtol=1e-9, atol=1e-12))
        rows = finer if valid_finer else (row,)
        source.add("intrabar" if valid_finer else "fixed_ohlc")
        for fine_offset, fine_row in enumerate(rows):
            o, h, l, c = map(float, fine_row[:4])
            time = fine_row[4] if len(fine_row) > 4 else bars.time[index]
            if valid_finer and len(fine_row) <= 4 and hasattr(bars, "intrabar_step_ms"):
                time = bars.time[index] + np.timedelta64(
                    fine_offset * bars.intrabar_step_ms, "ms"
                )
            if path_policy == "fixed" and getattr(bars, "agg_trade_prices", None) is None:
                status = walk(state, (o, h, l, c), index, time, False)
                if status:
                    return result(status, state, state["additions"])
                continue
            primary = branch(state)
            alternate = branch(state)
            primary_status = walk(primary, (o, h, l, c), index, time, False)
            alternate_status = walk(alternate, (o, h, l, c), index, time, True)
            if (primary_status, primary["additions"]) != (alternate_status, alternate["additions"]):
                resolver = getattr(bars, "agg_trade_prices", None)
                prices = None if resolver is None else resolver(time, (o, h, l, c), valid_finer)
                if prices is not None:
                    source.add("agg_trades")
                    status = None
                    for price in prices:
                        status = advance(state, float(price), index, time)
                        if status:
                            return result(status, state, state["additions"])
                    state["exit_price"] = c
                    continue
                if getattr(bars, "require_resolved_path", False):
                    raise ValueError(
                        f"Unresolved candle path at {time}: aggTrades data is missing "
                        "or does not match the candle OHLC"
                    )
                if path_policy == "strict":
                    return result("ambiguous", state)
            if path_policy == "fixed":
                state, status = primary, primary_status
            else:
                state, status = pick_worse(primary, primary_status, alternate, alternate_status)
            if status:
                return result(status, state, state["additions"])
    return result("unresolved", state)


def martingale_labels(bars, params=MartingaleLabelParams(), limit=None):
    total = len(bars.close) if limit is None else min(limit, len(bars.close))
    return [martingale_label(bars, i, params) for i in range(total)]


def martingale_metadata(bars, params):
    def descriptor(columns):
        digest = hashlib.sha256()
        for column in columns:
            values = np.asarray(column).astype(str)
            digest.update(str(values.shape).encode())
            digest.update(values.tobytes())
        return digest.hexdigest()
    fine = getattr(bars, "intrabar", None)
    return {"schema": "martingale_close_cap9_v1", "price_parameters": asdict(params),
            "entry": "close", "replay_start": "next_bar", "cap": 9,
            "path": "long_OLHC_short_OHLC", "intrabar": "validated_on_price_event_after_5m_gate",
            "start": str(bars.time[0]), "end": str(bars.time[-1]), "rows": len(bars.close),
            "main_sha256": descriptor((bars.time, bars.open, bars.high, bars.low, bars.close)),
            "intrabar_sha256": None if fine is None else descriptor(
                (np.asarray([]) if row is None else row for row in fine))}


def attach_martingale_label(df, para, label_col="label", intrabar_df=None):
    from types import SimpleNamespace
    times = df["open_time_ms_utc"].to_numpy()
    intrabar = None
    if intrabar_df is not None:
        interval = get_interval_ms(para.interval)
        fine_interval = get_interval_ms(para.resolve_tbm_intrabar_interval())
        fine_times = intrabar_df["open_time_ms_utc"].to_numpy()
        intrabar = []
        for time in times:
            left, right = np.searchsorted(fine_times, (time, time + interval))
            part = intrabar_df.iloc[left:right]
            complete = np.array_equal(fine_times[left:right], np.arange(time, time + interval, fine_interval))
            intrabar.append(part[["open", "high", "low", "close", "open_time_ms_utc"]].to_numpy()
                            if complete else None)
    bars = SimpleNamespace(time=times, intrabar=intrabar,
                           **{name: df[name].to_numpy() for name in ("open", "high", "low", "close")})
    bars.intrabar_step_ms = get_interval_ms(para.resolve_tbm_intrabar_interval() or "1m")
    bars.agg_trade_prices = AggTradeResolver(
        get_interval_ms(para.interval), bars.intrabar_step_ms
    )
    bars.require_resolved_path = True
    labels = martingale_labels(bars, para.price_params())
    df[label_col] = pd.array([item.label for item in labels], dtype="Int64")
    for name in ("status", "max_additions", "entry_price", "exit_index", "exit_time", "exit_price", "path_source"):
        df["martingale_" + name] = [getattr(item, name) for item in labels]
    df.attrs["martingale_metadata"] = martingale_metadata(bars, para.price_params())
    return df


def attach_label(df, para=BaseDefine, label_col="label", intrabar_df=None):
    df = attch_open_time_sn(para, df)
    if isinstance(para, MartingaleDefine):
        return attach_martingale_label(df, para, label_col, intrabar_df)
    if isinstance(para, PureBinaryDefine):
        return attach_pure_binary_label(df, para=para, label_col=label_col, intrabar_df=intrabar_df)
    if para.label_type == "FTHL":
        df = attach_fthl_label(df, para=para, label_col=label_col)
    elif para.label_type == "TBM":
        df = attach_triple_barrier_label(df, para=para, label_col=label_col, intrabar_df=intrabar_df)
    elif para.label_type == "TBM_TREND":
        df = attach_triple_barrier_trend_label(df, para=para, label_col=label_col)
    elif para.label_type == "BBM":
        df = attach_binary_barrier_label(df, para=para, label_col=label_col, verbose=True, intrabar_df=intrabar_df)
    return df


class BarrierPathResolver:
    """Resolve competing price barriers using validated 1m candles, then trades."""

    def __init__(self, df, para, intrabar_df=None):
        self.df = df
        self.interval = get_interval_ms(para.interval)
        self.times = df["open_time_ms_utc"].to_numpy(dtype=np.int64)
        self.ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
        if intrabar_df is None and self.interval > 60_000:
            from pathlib import Path
            path = Path(market_data_path(replace(para, interval="1m")))
            if path.is_file():
                intrabar_df = pd.read_csv(path, usecols=[
                    "open_time_ms_utc", "open", "high", "low", "close",
                ])
        self.fine_times = None
        if intrabar_df is not None:
            self.fine_times = intrabar_df["open_time_ms_utc"].to_numpy(dtype=np.int64)
            if np.any(np.diff(self.fine_times) <= 0):
                raise ValueError("Barrier resolution requires strictly increasing 1m timestamps")
            self.fine_ohlc = intrabar_df[["open", "high", "low", "close"]].to_numpy(dtype=float)
        self.trades = AggTradeResolver(self.interval, 60_000, source=para)
        self.cache = {}

    def rows(self, index):
        if index not in self.cache:
            moment, row = int(self.times[index]), self.ohlc[index]
            rows = [(moment, row, False)]
            if self.interval > 60_000 and self.interval % 60_000 == 0 and self.fine_times is not None:
                left, right = np.searchsorted(self.fine_times, [moment, moment + self.interval])
                fine = self.fine_ohlc[left:right]
                expected = np.arange(moment, moment + self.interval, 60_000)
                if (
                    np.array_equal(self.fine_times[left:right], expected)
                    and all(_martingale_valid_row(item) for item in fine)
                    and np.allclose(
                        [fine[0, 0], fine[:, 1].max(), fine[:, 2].min(), fine[-1, 3]],
                        row, rtol=1e-9, atol=1e-12,
                    )
                ):
                    rows = [(int(time), item, True) for time, item in zip(expected, fine)]
            self.cache[index] = rows
            if len(self.cache) > 4096:
                del self.cache[next(iter(self.cache))]
        return self.cache[index]

    def events(self, moment, row, is_fine, barriers):
        """Return ordered simultaneous-event groups, or None for unresolved order."""
        if not _martingale_valid_row(row):
            return None
        def touched(price, barrier):
            _, level, upward = barrier
            return price >= level if upward else price <= level
        remaining = list(barriers)
        events = []
        opening = [item for item in remaining if touched(row[0], item)]
        if opening:
            events.append([item[0] for item in opening])
            remaining = [item for item in remaining if item not in opening]
        hits = [item for item in remaining if touched(row[1] if item[2] else row[2], item)]
        if len(hits) <= 1:
            return events + [[item[0]] for item in hits]
        if all(isinstance(item[0], str) and item[0].endswith("sl") for item in hits):
            return events + [[item[0] for item in hits]]
        if len({item[2] for item in hits}) == 1:
            hits.sort(key=lambda item: item[1], reverse=not hits[0][2])
            previous_level = None
            for item in hits:
                if item[1] == previous_level:
                    events[-1].append(item[0])
                else:
                    events.append([item[0]])
                previous_level = item[1]
            return events
        try:
            prices = self.trades(moment, row, is_fine)
        except (OSError, ValueError, KeyError) as exc:
            logging.getLogger(__name__).warning(
                "Cannot resolve barrier order at %s UTC: %s",
                pd.Timestamp(moment, unit="ms", tz="UTC"), exc,
            )
            return None
        if prices is None:
            return None
        remaining = hits
        previous = row[0]
        for price in prices:
            hits = [item for item in remaining if touched(price, item)]
            hits.sort(key=lambda item: abs(item[1] - previous))
            for item in hits:
                if events and item[1] == previous:
                    events[-1].append(item[0])
                else:
                    events.append([item[0]])
                previous = item[1]
            remaining = [item for item in remaining if item not in hits]
            previous = price
        return events


def resolve_binary_conflicts(df, para, labels, reach_times, scan_lens, invalid_reasons,
                             upper, lower, intrabar_df=None):
    """Revisit only same-bar dual hits; retain fast kernel results elsewhere."""
    if not np.any(invalid_reasons == 1):
        return
    resolver = BarrierPathResolver(df, para, intrabar_df)
    for anchor in np.flatnonzero(invalid_reasons == 1):
        index = anchor + int(scan_lens[anchor])
        barriers = [(1, upper[anchor], True), (-1, lower[anchor], False)]
        for moment, row, is_fine in resolver.rows(index):
            events = resolver.events(moment, row, is_fine, barriers)
            if events is None:
                break
            if not events:
                continue
            if len(events[0]) == 1:
                labels[anchor] = events[0][0]
                reach_times[anchor] = scan_lens[anchor]
                invalid_reasons[anchor] = 0
            break


def resolve_tbm_conflicts(df, para, thresholds, labels, reach_times, side_times, intrabar_df):
    """Replay ambiguous TBM anchors while preserving main-close take-profit rules."""
    if not np.any(labels == _SIGNAL_INVALID):
        return
    resolver = BarrierPathResolver(df, para, intrabar_df)
    window = int(para.predict_num)
    high_low = _tbm_take_profit_uses_high_low(para)
    close = df["close"].to_numpy(dtype=float)
    for anchor in np.flatnonzero(labels == _SIGNAL_INVALID):
        if anchor + window >= len(df):
            continue
        future_times = resolver.times[anchor + 1:anchor + window + 1]
        if not np.array_equal(
            future_times, resolver.times[anchor] + np.arange(1, window + 1) * resolver.interval,
        ):
            continue
        ltp, lsl, stp, ssl = thresholds[anchor]
        barriers = {
            "ltp": ("ltp", close[anchor] * (1 + ltp), True),
            "lsl": ("lsl", close[anchor] * (1 - lsl), False),
            "stp": ("stp", close[anchor] * (1 - stp), False),
            "ssl": ("ssl", close[anchor] * (1 + ssl), True),
        }
        active = {"l": True, "s": True}
        outcomes = {}
        unresolved = False
        for index in range(anchor + 1, anchor + window + 1):
            rows = resolver.rows(index)
            for offset, (moment, row, fine) in enumerate(rows):
                current = [barrier for name, barrier in barriers.items()
                           if active[name[0]] and (high_low or name.endswith("sl"))]
                events = resolver.events(moment, row, fine, current)
                if events is None:
                    unresolved = True
                    break
                if not high_low and offset == len(rows) - 1:
                    closing = [name for name in ("ltp", "stp") if active[name[0]] and (
                        row[3] >= barriers[name][1] if barriers[name][2] else row[3] <= barriers[name][1]
                    )]
                    if closing:
                        events.append(closing)
                distance = index - anchor + (offset + 1) / len(rows) - 1
                for group in events:
                    if all(name in group and active[name[0]] for name in ("ltp", "stp")):
                        unresolved = True
                        break
                    for side in ("l", "s"):
                        hits = [name for name in group if name[0] == side and active[side]]
                        if len(hits) > 1:
                            unresolved = True
                            break
                        if hits:
                            active[side] = False
                            outcomes[hits[0]] = distance
                    if unresolved:
                        break
                    if any(name.endswith("tp") for name in outcomes):
                        break
                if unresolved or not any(active.values()) or any(name.endswith("tp") for name in outcomes):
                    break
            if unresolved or not any(active.values()) or any(name.endswith("tp") for name in outcomes):
                break
        if unresolved:
            continue
        first_long = outcomes.get("ltp", float("inf"))
        first_short = outcomes.get("stp", float("inf"))
        # Equal minute distances can still have ordered trade events. The
        # insertion order records their sequence within that minute.
        winners = [name for name in outcomes if name.endswith("tp")]
        if first_long == first_short and first_long != float("inf"):
            winner = winners[0]
        elif first_long < first_short:
            winner = "ltp"
        elif first_short < first_long:
            winner = "stp"
        else:
            winner = None
        labels[anchor] = (
            _SIGNAL_POSITIVE if winner == "ltp" else _SIGNAL_NEGATIVE if winner == "stp" else _SIGNAL_NEUTRAL
        )
        reach_times[anchor] = outcomes[winner] if winner else window
        for name, values in zip(("ltp", "lsl", "stp", "ssl"), side_times):
            values[anchor] = outcomes.get(name, -1.0)


def attach_fthl_label(df, para=BaseDefine, label_col="label"):
    """
    Path-dependent asymmetric labeling logic.
    """
    time_col = "open_time_ms_utc"
    time_values = df[time_col].values

    # 1. Compute asymmetric dynamic thresholds
    df = calculate_thresholds(df, para)

    # 2. Physical time anchoring (unchanged)
    interval_ms = get_interval_ms(para.interval)
    target_times = time_values + (para.predict_num * interval_ms)
    target_indices = np.searchsorted(time_values, target_times, side="left")
    in_bounds = target_indices < len(df)
    safe_idx = np.where(in_bounds, target_indices, 0)
    final_valid_mask = in_bounds & (time_values[safe_idx] == target_times)

    # 3. Compute forward return and extreme moves (unchanged)
    future_close = np.where(final_valid_mask, df["close"].values[safe_idx], np.nan)
    pct_final = np.log(future_close / df["close"])

    high_mtx = np.column_stack([df["high"].shift(-i).values for i in range(1, para.predict_num + 1)])
    low_mtx = np.column_stack([df["low"].shift(-i).values for i in range(1, para.predict_num + 1)])

    steps = (target_indices - np.arange(len(df))).clip(1, para.predict_num)
    future_high_max = np.maximum.accumulate(high_mtx, axis=1)[np.arange(len(df)), steps - 1]
    future_low_min = np.minimum.accumulate(low_mtx, axis=1)[np.arange(len(df)), steps - 1]

    max_drawdown = (future_low_min - df["close"]) / df["close"]
    max_runup = (future_high_max - df["close"]) / df["close"]

    # 4. Apply asymmetric logic
    # Long: use long-side thresholds
    cond_long = final_valid_mask & (pct_final > df["threshold_long"]) & (max_drawdown > -df["stop_threshold_long"])

    # Short: use short-side thresholds
    cond_short = final_valid_mask & (pct_final < -df["threshold_short"]) & (max_runup < df["stop_threshold_short"])

    # 5. Build labels
    conditions = [~final_valid_mask, cond_short, cond_long]
    choices = [Signal.INVALID, Signal.NEGATIVE, Signal.POSITIVE]
    df[label_col] = np.select(conditions, choices, default=Signal.NEUTRAL).astype(int)

    # volatility normalized return
    df["trend_strength"] = np.where(pct_final >= 0, pct_final / (df["threshold_long"] + eps), np.abs(pct_final) / (df["threshold_short"] + eps))

    # Handle invalid rows (out-of-bounds in physical time)
    df.loc[~final_valid_mask, "trend_strength"] = np.nan

    return df


def plot_label_proportions_by_expected_vol(
    df,
    output_path,
    label_col="label",
    vol_col="expected_vol",
    bins=200,
):
    """Plot per-label proportions across equal-width expected-volatility bins."""
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")
    if vol_col not in df.columns:
        raise ValueError(f"Missing volatility column: {vol_col}")
    if bins < 1:
        raise ValueError("bins must be at least 1")

    signal_labels = [
        int(Signal.NEGATIVE),
        int(Signal.NEUTRAL),
        int(Signal.POSITIVE),
    ]
    values = df[[vol_col, label_col]].copy()
    values[vol_col] = pd.to_numeric(values[vol_col], errors="coerce")
    values[label_col] = pd.to_numeric(values[label_col], errors="coerce")
    values = values[np.isfinite(values[vol_col]) & values[label_col].notna()]
    if not values[label_col].mod(1).eq(0).all():
        raise ValueError(f"Labels in {label_col} must be integer Signal values")
    observed_labels = set(values[label_col].astype(int).unique())
    unexpected_labels = observed_labels - {*signal_labels, int(Signal.INVALID)}
    if unexpected_labels:
        raise ValueError(f"Unexpected signal labels: {sorted(unexpected_labels)}")

    values = values[values[label_col].isin(signal_labels)].copy()
    if values.empty:
        raise ValueError("No valid signal labels with finite expected_vol values")

    minimum_volatility = float(values[vol_col].min())
    maximum_volatility = float(values[vol_col].max())
    if minimum_volatility == maximum_volatility:
        bin_edges = np.asarray([minimum_volatility, maximum_volatility])
        values["_volatility_bin"] = 0
        x_values = np.asarray([minimum_volatility])
        bin_count = 1
    else:
        bin_edges = np.linspace(minimum_volatility, maximum_volatility, bins + 1)
        values["_volatility_bin"] = pd.cut(
            values[vol_col],
            bins=bin_edges,
            labels=False,
            include_lowest=True,
        ).astype(int)
        x_values = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_count = bins

    bin_index = pd.RangeIndex(bin_count)
    summary = pd.DataFrame(
        {
            "expected_vol": x_values,
            "sample_count": (
                values.groupby("_volatility_bin", observed=True)
                .size()
                .reindex(bin_index, fill_value=0)
                .to_numpy()
            ),
        }
    )
    proportions = pd.crosstab(
        values["_volatility_bin"],
        values[label_col].astype(int),
    ).reindex(bin_index, fill_value=0)
    sample_counts = summary["sample_count"].to_numpy()
    for label in signal_labels:
        summary[f"label_{label}_pct"] = np.divide(
            proportions[label].to_numpy() * 100,
            sample_counts,
            out=np.full(bin_count, np.nan),
            where=sample_counts > 0,
        )

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    try:
        for label, name in (
            (int(Signal.NEGATIVE), "Negative"),
            (int(Signal.NEUTRAL), "Neutral"),
            (int(Signal.POSITIVE), "Positive"),
        ):
            axis.plot(
                summary["expected_vol"],
                summary[f"label_{label}_pct"],
                marker="o",
                markersize=3,
                label=name,
            )
        axis.set(
            xlabel="Expected volatility",
            ylabel="Label proportion (%)",
            title="Label proportions by expected volatility",
            ylim=(0, 100),
        )
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        figure.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        figure.savefig(output_path, dpi=160)
    finally:
        figure.clear()

    return summary.reset_index(drop=True)


def print_zret_statistics(df, label_col="label"):
    print("\n================ trend_strength Statistics ================\n")

    valid = df["trend_strength"].notna()

    overall = df.loc[valid, "trend_strength"]

    print("Overall trend_strength distribution:")
    print(overall.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))

    print("\nBy label:")

    for label in sorted(df[label_col].unique()):
        sub = df.loc[(df[label_col] == label) & valid, "trend_strength"]

        if len(sub) == 0:
            continue

        print(f"\nLabel {label}  count={len(sub)}")
        print(sub.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))


def _tbm_take_profit_uses_high_low(para) -> bool:
    mode = para.tbm_take_profit_price
    if mode is None:
        raise ValueError("tbm_take_profit_price is required when label_type is " f"{para.label_type!r}; use 'close' or 'high_low'")
    if mode == "close":
        return False
    if mode == "high_low":
        return True
    raise ValueError("tbm_take_profit_price must be 'close' or 'high_low', " f"got {mode!r}")


@njit(cache=False)
def fast_triple_barrier_kernel(
    close,
    high,
    low,
    thresholds,
    window,
    take_profit_use_high_low=False,
    anchor_close=None,
    window_starts=None,
    valid_windows=None,
    take_profit_mask=None,
):
    """Scan barriers from main candles or explicitly aligned finer-candle paths."""
    n = len(thresholds)
    labels = np.full(n, _SIGNAL_NEUTRAL, dtype=np.int32)
    reach_times = np.full(n, window, dtype=np.int32)
    long_tp_times = np.full(n, -1, dtype=np.int32)
    long_sl_times = np.full(n, -1, dtype=np.int32)
    short_tp_times = np.full(n, -1, dtype=np.int32)
    short_sl_times = np.full(n, -1, dtype=np.int32)

    l_tp_p = thresholds[:, 0]
    l_sl_p = thresholds[:, 1]
    s_tp_p = thresholds[:, 2]
    s_sl_p = thresholds[:, 3]

    for i in range(n):
        if window_starts is None:
            if i + window >= n:
                continue
            start = i + 1
            p0 = close[i]
        else:
            if not valid_windows[i]:
                labels[i] = _SIGNAL_INVALID
                reach_times[i] = -1
                continue
            start = window_starts[i]
            p0 = anchor_close[i]

        # Independent price barriers
        l_tp = p0 * (1 + l_tp_p[i])
        l_sl = p0 * (1 - l_sl_p[i])
        s_tp = p0 * (1 - s_tp_p[i])
        s_sl = p0 * (1 + s_sl_p[i])

        # Tracks whether this sample ever hit its target inside the window
        first_l_tp = window + 1
        first_s_tp = window + 1

        # Tracks whether this side already "died" on its stop loss
        l_active = True
        s_active = True

        for j in range(1, window + 1):
            curr_idx = start + j - 1
            h, l, c = high[curr_idx], low[curr_idx], close[curr_idx]
            tp_allowed = take_profit_mask is None or take_profit_mask[curr_idx]

            # --- long path ---
            if l_active:
                long_tp_price = h if take_profit_use_high_low else c
                long_tp_hit = tp_allowed and long_tp_price >= l_tp
                long_sl_hit = l <= l_sl
                if long_tp_hit and long_sl_hit:
                    l_active = False
                    labels[i] = _SIGNAL_INVALID
                    reach_times[i] = -1
                elif long_tp_hit:
                    first_l_tp = j
                    long_tp_times[i] = j
                    l_active = False  # target reached, stop updating
                elif long_sl_hit:
                    long_sl_times[i] = j
                    l_active = False  # dead

            # --- short path ---
            if s_active:
                short_tp_price = l if take_profit_use_high_low else c
                short_tp_hit = tp_allowed and short_tp_price <= s_tp
                short_sl_hit = h >= s_sl
                if short_tp_hit and short_sl_hit:
                    s_active = False
                    labels[i] = _SIGNAL_INVALID
                    reach_times[i] = -1
                elif short_tp_hit:
                    first_s_tp = j
                    short_tp_times[i] = j
                    s_active = False
                elif short_sl_hit:
                    short_sl_times[i] = j
                    s_active = False

            # Leave early once both sides have a result (TP or SL)
            if not l_active and not s_active:
                break

        # --- final decision ---
        # Only a side that "won" its own path (TP before SL) may take part in the comparison
        if labels[i] == _SIGNAL_INVALID:
            continue
        if first_l_tp <= window and first_l_tp == first_s_tp:
            labels[i] = _SIGNAL_INVALID
            reach_times[i] = -1
        elif first_l_tp <= window and first_l_tp < first_s_tp:
            labels[i] = _SIGNAL_POSITIVE
            reach_times[i] = first_l_tp
        elif first_s_tp <= window and first_s_tp < first_l_tp:
            labels[i] = _SIGNAL_NEGATIVE
            reach_times[i] = first_s_tp
        else:
            labels[i] = _SIGNAL_NEUTRAL
            # reach_times keeps its default or is set to the time of the first SL

    return (
        labels,
        reach_times,
        long_tp_times,
        long_sl_times,
        short_tp_times,
        short_sl_times,
    )


def attach_triple_barrier_label(df, para=BaseDefine, label_col="label", intrabar_df=None):
    """Label main candles; finer scans report distances in fractional main bars."""
    # 1. Base thresholds
    df = calculate_thresholds(df, para)

    # 2. Prepare the underlying data
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    thresholds = np.column_stack(
        [df["threshold_long"].values, df["stop_threshold_long"].values, df["threshold_short"].values, df["stop_threshold_short"].values]
    ).astype(np.float64)

    window = int(para.predict_num)
    if window <= 0:
        raise ValueError("predict_num must be positive for TBM labels")
    use_high_low = _tbm_take_profit_uses_high_low(para)
    interval_ms = get_interval_ms(para.interval)
    # 3. Call the numba accelerated kernel
    (
        labels,
        reach_times,
        long_tp_times,
        long_sl_times,
        short_tp_times,
        short_sl_times,
    ) = fast_triple_barrier_kernel(
        close,
        high,
        low,
        thresholds,
        window,
        use_high_low,
    )

    reach_times, long_tp_times, long_sl_times, short_tp_times, short_sl_times = (
        values.astype(float) for values in
        (reach_times, long_tp_times, long_sl_times, short_tp_times, short_sl_times)
    )
    resolve_tbm_conflicts(
        df, para, thresholds, labels, reach_times,
        (long_tp_times, long_sl_times, short_tp_times, short_sl_times), intrabar_df,
    )

    # 4. Write the results back
    df[label_col] = labels
    df["reach_time"] = reach_times
    df["tbm_long_tp_bars"] = long_tp_times
    df["tbm_long_sl_bars"] = long_sl_times
    df["tbm_short_tp_bars"] = short_tp_times
    df["tbm_short_sl_bars"] = short_sl_times

    # 5. Physical time check (masking)
    # Makes sure the timestamp predict_num steps later lines up with physical time
    time_values = df["open_time_ms_utc"].values
    target_times = time_values + (window * interval_ms)
    target_indices = np.searchsorted(time_values, target_times, side="left")

    in_bounds = target_indices < len(df)
    time_match = np.zeros(len(df), dtype=np.bool_)
    valid_idx = np.where(in_bounds)[0]
    time_match[valid_idx] = time_values[target_indices[valid_idx]] == target_times[valid_idx]

    # Estimator warmup must not silently produce neutral labels.
    valid_label = time_match & np.isfinite(df["expected_vol"].to_numpy())
    df.loc[~valid_label, label_col] = Signal.INVALID
    df.loc[~valid_label, "reach_time"] = -1
    for col in TBM_REACH_TIME_COLUMNS.values():
        df.loc[~valid_label, col] = -1

    # Assign one primary reason per invalid anchor so counts are additive.
    finite_estimate = np.isfinite(df["expected_vol"].to_numpy())
    warmup_bars = (
        max(para.vol_ewma_span, para.vol_sma_window) - 1
        if para.vol_method == "hybrid" else 0
    )
    invalid = df[label_col].to_numpy() == int(Signal.INVALID)
    remaining = invalid.copy()
    reason_masks = {
        "volatility_warmup": ~finite_estimate & (np.arange(len(df)) < warmup_bars),
        "invalid_volatility_estimate": ~finite_estimate,
        "insufficient_future_window": target_times > time_values[-1],
        "future_time_gap": ~time_match,
        "unresolved_barrier_order": np.ones(len(df), dtype=bool),
    }
    reason_counts = {}
    for reason, mask in reason_masks.items():
        selected = remaining & mask
        reason_counts[reason] = int(selected.sum())
        remaining &= ~selected
    df.attrs["tbm_invalid_reason_counts"] = reason_counts

    return df


@njit(cache=False)
def fast_triple_barrier_trend_kernel(
    close,
    high,
    low,
    thresholds,
    window,
    conflict_policy=0,
    take_profit_use_high_low=False,
):
    """
    Triple Barrier Trend Label Kernel.

    Difference from normal Triple Barrier:
    - For each anchor point i, search path i+1 ... i+window.
    - If anchor i independently hits POSITIVE/NEGATIVE at step j,
      then assign the same trend label to [i, i+j].
    - Labels propagated from a previous anchor do NOT create new anchors.
      Only the current i's own triple-barrier result can propagate further.

    conflict_policy:
        0 = first anchor wins.
            If a point was already labeled by an earlier trend segment,
            do not overwrite it.
        1 = last anchor wins.
            Later independent anchors can overwrite existing propagated labels.

    Returns:
        trend_labels:
            Final trend-expanded labels.
        anchor_labels:
            Raw triple-barrier labels at each anchor i before propagation.
        anchor_reach_times:
            Reach time of the raw anchor.
        trend_source_idx:
            Which anchor assigned the final trend label.
            -1 means no trend source.
    """
    n = len(close)

    # final expanded label
    trend_labels = np.full(n, _SIGNAL_NEUTRAL, dtype=np.int32)

    # raw anchor result, not propagated
    anchor_labels = np.full(n, _SIGNAL_NEUTRAL, dtype=np.int32)
    anchor_reach_times = np.full(n, window, dtype=np.int32)

    # source index of propagated trend label
    trend_source_idx = np.full(n, -1, dtype=np.int32)

    l_tp_p = thresholds[:, 0]
    l_sl_p = thresholds[:, 1]
    s_tp_p = thresholds[:, 2]
    s_sl_p = thresholds[:, 3]

    for i in range(n - window):
        p0 = close[i]

        # Long-side barriers
        l_tp = p0 * (1.0 + l_tp_p[i])
        l_sl = p0 * (1.0 - l_sl_p[i])

        # Short-side barriers
        s_tp = p0 * (1.0 - s_tp_p[i])
        s_sl = p0 * (1.0 + s_sl_p[i])

        first_l_tp = window + 1
        first_s_tp = window + 1

        l_active = True
        s_active = True

        # ===== 1. Raw triple barrier path search =====
        for j in range(1, window + 1):
            curr_idx = i + j

            h = high[curr_idx]
            l = low[curr_idx]
            c = close[curr_idx]

            # Long path
            if l_active:
                long_tp_price = h if take_profit_use_high_low else c
                if long_tp_price >= l_tp:
                    first_l_tp = j
                    l_active = False
                elif l <= l_sl:
                    l_active = False

            # Short path
            if s_active:
                short_tp_price = l if take_profit_use_high_low else c
                if short_tp_price <= s_tp:
                    first_s_tp = j
                    s_active = False
                elif h >= s_sl:
                    s_active = False

            if not l_active and not s_active:
                break

        # ===== 2. Decide raw anchor label =====
        out_label = _SIGNAL_NEUTRAL
        reach_time = window

        if first_l_tp <= window and first_l_tp < first_s_tp:
            out_label = _SIGNAL_POSITIVE
            reach_time = first_l_tp

        elif first_s_tp <= window and first_s_tp < first_l_tp:
            out_label = _SIGNAL_NEGATIVE
            reach_time = first_s_tp

        else:
            out_label = _SIGNAL_NEUTRAL
            reach_time = window

        anchor_labels[i] = out_label
        anchor_reach_times[i] = reach_time

        # ===== 3. Trend propagation =====
        # Only POSITIVE / NEGATIVE anchors can propagate.
        # Propagated labels themselves do not create new anchors.
        if out_label == _SIGNAL_NEGATIVE or out_label == _SIGNAL_POSITIVE:
            end_idx = i + reach_time
            if end_idx >= n:
                end_idx = n - 1

            for k in range(i, end_idx + 1):
                if conflict_policy == 0:
                    # first anchor wins
                    if trend_source_idx[k] == -1:
                        trend_labels[k] = out_label
                        trend_source_idx[k] = i
                else:
                    # last anchor wins
                    trend_labels[k] = out_label
                    trend_source_idx[k] = i

    return trend_labels, anchor_labels, anchor_reach_times, trend_source_idx


def attach_triple_barrier_trend_label(
    df,
    para=BaseDefine,
    label_col="label",
    conflict_policy="first",
):
    """
    Attach Triple Barrier Trend labels.

    This label is different from normal triple barrier:

    Normal TBM:
        label[i] only describes whether point i itself hits TP/SL
        within predict_num bars.

    Trend TBM:
        if point A independently hits POSITIVE/NEGATIVE at time B,
        then labels A...B are assigned the same direction.

    Important:
        A propagated label at time B does NOT become a new signal source.
        Only B's own independent triple-barrier result can propagate further.

    conflict_policy:
        "first":
            Earlier trend segment has priority.
            This preserves the statement: once A->B is judged as one trend,
            labels from A to B stay the same.
        "last":
            Later independent anchors can overwrite earlier propagated labels.
            This is more reactive, but less strict.
    """

    df = df.copy()

    # 1. Calculate thresholds using the same logic as normal TBM
    df = calculate_thresholds(df, para)

    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    thresholds = np.column_stack(
        [
            df["threshold_long"].values,
            df["stop_threshold_long"].values,
            df["threshold_short"].values,
            df["stop_threshold_short"].values,
        ]
    ).astype(np.float64)

    window = int(para.predict_num)

    if conflict_policy == "first":
        conflict_code = 0
    elif conflict_policy == "last":
        conflict_code = 1
    else:
        raise ValueError(f"Unsupported conflict_policy={conflict_policy}. " "Use 'first' or 'last'.")

    # 2. Run trend kernel
    trend_labels, anchor_labels, anchor_reach_times, trend_source_idx = fast_triple_barrier_trend_kernel(
        close=close,
        high=high,
        low=low,
        thresholds=thresholds,
        window=window,
        conflict_policy=conflict_code,
        take_profit_use_high_low=_tbm_take_profit_uses_high_low(para),
    )

    # 3. Physical time alignment check
    interval_ms = get_interval_ms(para.interval)
    time_values = df["open_time_ms_utc"].values

    target_times = time_values + (window * interval_ms)
    target_indices = np.searchsorted(time_values, target_times, side="left")

    in_bounds = target_indices < len(df)

    time_match = np.zeros(len(df), dtype=np.bool_)
    valid_idx = np.where(in_bounds)[0]
    time_match[valid_idx] = time_values[target_indices[valid_idx]] == target_times[valid_idx]

    # 4. Apply invalid mask
    trend_labels[~time_match] = int(Signal.INVALID)
    anchor_labels[~time_match] = int(Signal.INVALID)
    anchor_reach_times[~time_match] = -1
    trend_source_idx[~time_match] = -1

    # 5. Save output columns
    df[label_col] = trend_labels.astype(int)

    # raw independent TBM result before trend propagation
    df["tb_anchor_label"] = anchor_labels.astype(int)
    df["tb_anchor_reach_time"] = anchor_reach_times.astype(int)

    # propagated trend source
    df["trend_source_idx"] = trend_source_idx.astype(int)

    # True means this row itself independently triggered TBM direction.
    df["is_tb_anchor"] = (df["tb_anchor_label"] == int(Signal.POSITIVE)) | (df["tb_anchor_label"] == int(Signal.NEGATIVE))

    # True means this row's final label comes from a previous anchor,
    # not from itself.
    df["is_trend_propagated"] = (df["trend_source_idx"] >= 0) & (df["trend_source_idx"] != np.arange(len(df)))

    return df


@njit(cache=False)
def fast_binary_barrier_kernel(
    close,
    high,
    low,
    time_sn,
    tp_long,
    tp_short,
    window,
    min_expected_move_pct=0.0,
):
    """
    Binary Barrier kernel: a simplified triple barrier with take-profit only
    and a fixed time barrier.

    For each anchor i, walk forward bar by bar until one of the two
    take-profit barriers is touched:
        upper = close[i] * (1 + tp_long[i])
        lower = close[i] * (1 - tp_short[i])

    - upper touched first  -> POSITIVE
    - lower touched first  -> NEGATIVE
    - both touched inside the same bar (order unknown) -> INVALID
    - no touch within ``window`` bars -> use the terminal close versus the
      anchor close to choose POSITIVE / NEGATIVE
    - equal terminal and anchor closes -> INVALID
    - insufficient future data / a time gap -> INVALID

    Returns:
        labels:      per-anchor label
        reach_times: number of bars from the anchor to the touching bar
                     (-1 when INVALID)
        scan_lens:   number of bars actually examined before stopping.
                     For INVALID rows this is how far the scan got.
        invalid_reasons: 0 = valid, 1 = both barriers hit in the same bar,
                     2 = incomplete window (data end / time gap),
                     3 = a barrier is below min_expected_move_pct,
                     4 = terminal close equals anchor close
    """
    n = len(close)

    labels = np.full(n, _SIGNAL_INVALID, dtype=np.int32)
    reach_times = np.full(n, -1, dtype=np.int32)
    scan_lens = np.zeros(n, dtype=np.int32)
    invalid_reasons = np.full(n, 2, dtype=np.int32)  # exhausted by default

    for i in range(n):
        if tp_long[i] < min_expected_move_pct or tp_short[i] < min_expected_move_pct:
            invalid_reasons[i] = 3
            continue

        p0 = close[i]

        upper = p0 * (1.0 + tp_long[i])
        lower = p0 * (1.0 - tp_short[i])

        limit = n - 1 - i
        if window < limit:
            limit = window

        base_sn = time_sn[i]

        for j in range(1, limit + 1):
            curr_idx = i + j

            # Contiguity check: a time gap makes the forward path unusable
            if time_sn[curr_idx] - base_sn != j:
                break

            scan_lens[i] = j

            hit_up = high[curr_idx] >= upper
            hit_dn = low[curr_idx] <= lower

            if hit_up and hit_dn:
                # Same bar touches both sides, order cannot be resolved
                labels[i] = _SIGNAL_INVALID
                reach_times[i] = -1
                invalid_reasons[i] = 1
                break
            elif hit_up:
                labels[i] = _SIGNAL_POSITIVE
                reach_times[i] = j
                invalid_reasons[i] = 0
                break
            elif hit_dn:
                labels[i] = _SIGNAL_NEGATIVE
                reach_times[i] = j
                invalid_reasons[i] = 0
                break

        # A complete window without a barrier touch is still a valid binary
        # target: classify it by the close at the fixed time barrier.  Do not
        # apply this fallback to truncated or discontinuous windows.
        if invalid_reasons[i] == 2 and scan_lens[i] == window:
            terminal_close = close[i + window]
            if terminal_close > p0:
                labels[i] = _SIGNAL_POSITIVE
                reach_times[i] = window
                invalid_reasons[i] = 0
            elif terminal_close < p0:
                labels[i] = _SIGNAL_NEGATIVE
                reach_times[i] = window
                invalid_reasons[i] = 0
            else:
                invalid_reasons[i] = 4

    return labels, reach_times, scan_lens, invalid_reasons


@njit(cache=False)
def fast_pure_binary_kernel(close, high, low, threshold_pct):
    """Find the first future bar reaching either configured inclusive barrier.

    Scan from the next row through the data end, without a time limit or
    time-gap restriction. Same-bar dual hits and no hits are INVALID.
    Valid labels use Signal.POSITIVE and Signal.NEGATIVE. Invalid reason codes
    are 0 for valid, 1 for same-bar dual hits, and 2 for no future hit.
    """
    n = len(close)
    labels = np.full(n, _SIGNAL_INVALID, dtype=np.int32)
    reach_times = np.full(n, -1, dtype=np.int32)
    scan_lens = np.zeros(n, dtype=np.int32)
    invalid_reasons = np.full(n, 2, dtype=np.int32)

    for i in range(n):
        upper = close[i] * (1.0 + threshold_pct)
        lower = close[i] * (1.0 - threshold_pct)
        for curr_idx in range(i + 1, n):
            scan_lens[i] = curr_idx - i
            hit_up = high[curr_idx] >= upper
            hit_down = low[curr_idx] <= lower
            if hit_up and hit_down:
                invalid_reasons[i] = 1
                break
            if hit_up or hit_down:
                labels[i] = _SIGNAL_POSITIVE if hit_up else _SIGNAL_NEGATIVE
                reach_times[i] = curr_idx - i
                invalid_reasons[i] = 0
                break

    return labels, reach_times, scan_lens, invalid_reasons


def attach_pure_binary_label(df, para: Optional[PureBinaryDefine] = None, label_col="label", verbose=True, intrabar_df=None):
    """Attach first-hit labels using configured symmetric return barriers.

    pure_binary_threshold_pct is a fractional return (0.01 means 1%).
    Neither predict_num nor volatility thresholds limit the search. Input
    rows must be ordered chronologically. The anchor bar itself is excluded.
    """
    if para is None:
        para = PureBinaryDefine()
    if not isinstance(para, PureBinaryDefine):
        raise TypeError("Pure binary labeling requires PureBinaryDefine")
    threshold_pct = float(para.pure_binary_threshold_pct)
    if not np.isfinite(threshold_pct) or not 0.0 < threshold_pct < 1.0:
        raise ValueError("pure_binary_threshold_pct must be finite and between 0 and 1 (exclusive)")
    df = df.copy()
    labels, reach_times, scan_lens, invalid_reasons = fast_pure_binary_kernel(
        df["close"].to_numpy(dtype=np.float64),
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        threshold_pct,
    )
    anchor_close = df["close"].to_numpy(dtype=float)
    resolve_binary_conflicts(
        df, para, labels, reach_times, scan_lens, invalid_reasons,
        anchor_close * (1 + threshold_pct), anchor_close * (1 - threshold_pct), intrabar_df,
    )
    df[label_col] = labels.astype(int)
    df["reach_time"] = reach_times.astype(int)
    df["scan_len"] = scan_lens.astype(int)
    df["invalid_reason"] = invalid_reasons.astype(int)
    if verbose:
        print(f"PURE_BINARY inclusive return threshold: {threshold_pct:.4%}")
        print_pure_binary_stats(df, label_col=label_col)
    return df


def print_pure_binary_stats(df, label_col="label"):
    """Print class shares of all samples and per-direction event-time percentiles.

    Event times count subsequent bars from the anchor, with the next bar
    counted as one. Percentiles use NumPy's default linear interpolation.
    INVALID samples are excluded from event-time statistics.
    """
    print("\n==================== PURE_BINARY Statistics ====================")
    total = len(df)
    print(f"Total Samples: {total}")
    if total == 0:
        print("Empty dataframe.\n")
        return

    labels = df[label_col].to_numpy()
    groups = [
        ("POSITIVE", labels == int(Signal.POSITIVE)),
        ("NEGATIVE", labels == int(Signal.NEGATIVE)),
        ("INVALID", labels == int(Signal.INVALID)),
    ]
    print(f"{'Label':<12} | {'Count':>10} | {'Share of all samples':>20}")
    for name, mask in groups:
        count = int(mask.sum())
        print(f"{name:<12} | {count:>10} | {count / total:>19.2%}")

    print("Reach Time Percentiles (bars after anchor; valid events only):")
    percentiles = [1, 5, 25, 50, 75, 90, 95, 99]
    for name, mask in groups[:2]:
        values = df.loc[mask, "reach_time"].to_numpy(dtype=float)
        if len(values) == 0:
            print(f"{name}: No events.")
            continue
        quantiles = np.percentile(values, percentiles)
        percentile_text = " | ".join(f"P{pct}: {value:.2f}" for pct, value in zip(percentiles, quantiles))
        print(
            f"{name}: Count: {len(values)} | Mean: {values.mean():.2f} | "
            f"Min: {values.min():.0f} | {percentile_text} | Max: {values.max():.0f}"
        )
    print("=" * 64 + "\n")


def attach_binary_barrier_label(
    df,
    para=BaseDefine,
    label_col="label",
    verbose=True,
    intrabar_df=None,
):

    df = df.copy()

    window = int(para.predict_num)
    if window <= 0:
        raise ValueError(f"predict_num must be positive for BBM labels, got {window}")

    # The barrier distance comes from expected volatility and the directional
    # multipliers. predict_num is the fixed maximum search/time-barrier length.
    df = calculate_thresholds(df, para)

    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    tp_long = df["threshold_long"].values.astype(np.float64)
    tp_short = df["threshold_short"].values.astype(np.float64)

    # 2. Bar sequence numbers, used to detect physical time gaps
    time_sn = df["open_time_sn"].values.astype(np.int64)

    # 3. Run the kernel
    labels, reach_times, scan_lens, invalid_reasons = fast_binary_barrier_kernel(
        close,
        high,
        low,
        time_sn,
        tp_long,
        tp_short,
        window,
        float(para.min_expected_move_pct),
    )
    resolve_binary_conflicts(
        df, para, labels, reach_times, scan_lens, invalid_reasons,
        close * (1 + tp_long), close * (1 - tp_short), intrabar_df,
    )

    # 4. Write the results back
    df[label_col] = labels.astype(int)
    df["reach_time"] = reach_times.astype(int)
    # How many bars the forward scan actually consumed (meaningful for INVALID rows)
    df["scan_len"] = scan_lens.astype(int)
    # 0 = valid, 1 = both barriers hit in the same bar,
    # 2 = incomplete window, 3 = threshold below min_expected_move_pct,
    # 4 = terminal close unchanged
    df["invalid_reason"] = invalid_reasons.astype(int)

    if verbose:
        print_binary_barrier_stats(df, label_col=label_col)

    return df


THRESHOLD_PERCENTILES = [1, 5, 25, 50, 75, 90, 95, 99]
TBM_REACH_TIME_COLUMNS = {
    "Long TP": "tbm_long_tp_bars",
    "Long SL": "tbm_long_sl_bars",
    "Short TP": "tbm_short_tp_bars",
    "Short SL": "tbm_short_sl_bars",
}
TBM_REACH_TIME_PERCENTILES = [1, 5, 25, 50, 75, 90, 95, 99]


def log_threshold_percentiles(df, logger=None, cols=("threshold_long", "threshold_short")):
    """
    Log the percentile distribution of the dynamic thresholds.
    Falls back to print() when no logger is given.
    """
    emit = logger.info if logger is not None else print

    header = " | ".join(f"P{p}".rjust(8) for p in THRESHOLD_PERCENTILES)
    emit(f"{'Threshold':<18} | {header}")

    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        pcts = np.percentile(vals, THRESHOLD_PERCENTILES)
        row = " | ".join(f"{v:8.4f}" for v in pcts)
        emit(f"{col:<18} | {row}")


def log_tbm_reach_time_percentiles(df, logger=None):
    """Log hit-distance percentiles for each TBM side and barrier."""
    emit = logger.info if logger is not None else print
    header = " | ".join(f"P{p}".rjust(8) for p in TBM_REACH_TIME_PERCENTILES)
    emit("\n=== TBM barrier-hit distance (bars) ===")
    emit(f"{'Barrier':<10} | {'Count':>8} | {header}")

    for name, col in TBM_REACH_TIME_COLUMNS.items():
        vals = df[col].to_numpy(dtype=np.float64)
        valid_labels = df["label"].to_numpy() != Signal.INVALID
        vals = vals[(vals >= 0) & valid_labels]
        if len(vals) == 0:
            row = " | ".join(f"{'n/a':>8}" for _ in TBM_REACH_TIME_PERCENTILES)
        else:
            pcts = np.percentile(vals, TBM_REACH_TIME_PERCENTILES)
            row = " | ".join(f"{v:8.1f}" for v in pcts)
        emit(f"{name:<10} | {len(vals):8d} | {row}")


def print_binary_barrier_stats(df, label_col="label"):
    """
    Print the Binary Barrier label distribution and reach-time percentiles
    (P50 / P90 / P95 / P99 / max) for POSITIVE / NEGATIVE / INVALID.

    For INVALID rows reach_time does not exist, so the scanned length
    (scan_len) is reported instead - it says how far the forward scan got
    before hitting an ambiguous bar or running out of data.
    """
    print("\n" + "=" * 20 + " 📊 Binary Barrier Statistics " + "=" * 20)

    total = len(df)
    if total == 0:
        print("Empty dataframe.")
        print("=" * 70 + "\n")
        return

    labels = df[label_col].values
    groups = [
        ("POSITIVE", labels == int(Signal.POSITIVE), "reach_time"),
        ("NEGATIVE", labels == int(Signal.NEGATIVE), "reach_time"),
        ("INVALID  (No/Ambig)", labels == int(Signal.INVALID), "scan_len"),
    ]

    print(f"Total Samples: {total}")
    print("-" * 70)

    # 1. Label distribution
    print(f"{'Label Type':<22} | {'Count':>10} | {'Percentage':>10}")
    for name, mask, _ in groups:
        cnt = int(mask.sum())
        print(f"{name:<22} | {cnt:>10} | {cnt / total * 100:>9.2f}%")

    # Breakdown of why rows are INVALID
    if "invalid_reason" in df.columns:
        reason = df["invalid_reason"].values
        inv_mask = labels == int(Signal.INVALID)
        same_bar = int((inv_mask & (reason == 1)).sum())
        exhausted = int((inv_mask & (reason == 2)).sum())
        below_min_move = int((inv_mask & (reason == 3)).sum())
        unchanged_close = int((inv_mask & (reason == 4)).sum())
        print(f"{'  - same-bar conflict':<22} | {same_bar:>10} | {same_bar / total * 100:>9.2f}%")
        print(f"{'  - incomplete window':<22} | {exhausted:>10} | {exhausted / total * 100:>9.2f}%")
        print(f"{'  - move below minimum':<22} | {below_min_move:>10} | {below_min_move / total * 100:>9.2f}%")
        print(f"{'  - unchanged close':<22} | {unchanged_close:>10} | {unchanged_close / total * 100:>9.2f}%")

    print("-" * 70)

    # 2. Scan-length distribution across every anchor. This makes it visible
    # whether most labels resolve early or pile up at the time barrier.
    if "scan_len" in df.columns:
        scan_len = df["scan_len"].to_numpy(dtype=float)
        scan_len = scan_len[np.isfinite(scan_len) & (scan_len >= 0)]
        print("🔎 Scan Length Percentiles (All Samples):")
        if len(scan_len):
            percentiles = np.percentile(scan_len, THRESHOLD_PERCENTILES)
            percentile_text = " | ".join(f"P{pct}: {value:.0f}" for pct, value in zip(THRESHOLD_PERCENTILES, percentiles))
            print(f"Count: {len(scan_len)} | Mean: {scan_len.mean():.2f} | " f"Min: {scan_len.min():.0f} | {percentile_text} | " f"Max: {scan_len.max():.0f}")
        else:
            print("No scan_len values.")
        print("-" * 70)

    # 3. Reach time percentiles
    print("⏱️ Reach Time Percentiles (Steps):")
    print(f"{'Group':<22} | {'Count':>8} | {'Mean':>8} | {'P50':>7} | {'P90':>7} | {'P95':>7} | {'P99':>7} | {'Max':>7}")

    for name, mask, col in groups:
        if col not in df.columns:
            continue
        vals = df.loc[mask, col].values
        vals = vals[vals >= 0]
        if len(vals) == 0:
            print(f"{name:<22} | {0:>8} | {'-':>8} | {'-':>7} | {'-':>7} | {'-':>7} | {'-':>7} | {'-':>7}")
            continue
        p50, p90, p95, p99 = np.percentile(vals, [50, 90, 95, 99])
        suffix = "" if col == "reach_time" else "  (scan_len)"
        print(f"{name:<22} | {len(vals):>8} | {vals.mean():>8.2f} | " f"{p50:>7.0f} | {p90:>7.0f} | {p95:>7.0f} | {p99:>7.0f} | {vals.max():>7}{suffix}")

    print("=" * 70 + "\n")


def print_label_performance_stats(df, para=BaseDefine):
    """
    Print the label distribution and detailed statistics of the reach time
    """
    print("\n" + "=" * 20 + " 📊 Triple Barrier Statistics " + "=" * 20)

    # 1. Basic information
    total_len = len(df)
    valid_df = df[df["label"] != Signal.INVALID].copy()
    predict_num = para.predict_num

    print(f"Total Samples: {total_len}")
    print(f"Valid Samples: {len(valid_df)} ({(len(valid_df)/total_len)*100:.2f}%)")
    print(f"Max Window (predict_num): {predict_num}")
    print("-" * 50)

    # 2. Label distribution
    label_counts = valid_df["label"].value_counts().sort_index()
    label_map = {
        Signal.NEGATIVE: "NEGATIVE (Short Win)",
        Signal.NEUTRAL: "NEUTRAL (Time-out/SL)",
        Signal.POSITIVE: "POSITIVE (Long Win)",
    }

    print(f"{'Label Type':<25} | {'Count':<10} | {'Percentage':<10}")
    for lbl, count in label_counts.items():
        name = label_map.get(lbl, "Unknown")
        pct = (count / len(valid_df)) * 100
        print(f"{name:<25} | {count:<10} | {pct:>8.2f}%")

    print("-" * 50)

    # 3. Reach time statistics (non neutral labels only)
    print("⏱️ Reach Time Descriptive Statistics (Steps):")

    # Descriptive statistics of reach_time per group
    stats = valid_df.groupby("label")["reach_time"].describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    # Rename the index for readability
    stats.index = stats.index.map(label_map)
    print(stats[["count", "mean", "min", "50%", "90%", "max"]])

    # 4. Efficiency analysis: fast trigger vs slow trigger
    print("\n🚀 Efficiency Analysis (Speed of Signal):")
    for lbl in [Signal.NEGATIVE, Signal.POSITIVE]:
        sub = valid_df[valid_df["label"] == lbl]
        if len(sub) > 0:
            name = label_map[lbl]
            # A "fast trigger" is defined as reaching the target within the first 25% of the window
            fast_threshold = predict_num * 0.25
            fast_hits = len(sub[sub["reach_time"] <= fast_threshold])
            fast_pct = (fast_hits / len(sub)) * 100

            # A "buzzer beater" is defined as reaching it only in the last 10% of the window
            slow_threshold = predict_num * 0.9
            slow_hits = len(sub[sub["reach_time"] >= slow_threshold])

            print(f"[{name}]")
            print(f"  - Fast Hits (<= {fast_threshold:.0f} steps): {fast_hits} ({fast_pct:.2f}%)")
            print(f"  - Slow Hits (>= {slow_threshold:.0f} steps): {slow_hits} ({(slow_hits/len(sub))*100:.2f}%)")
            print(f"  - Median Reach Time: {sub['reach_time'].median():.0f} steps")

    print("=" * 60 + "\n")
