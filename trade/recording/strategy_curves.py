"""Build per-strategy backtest and live curves from configured report artifacts."""

from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from math import isfinite
from tempfile import NamedTemporaryFile

from experiment.report_service import (
    PERIODS,
    combine_daily_account,
    load_report_dataset,
    load_report_details,
    materialize_period_report,
)
from trade.recording.history import connect
from trade.recording.history_report import complete_bill_dates, day_stamp, report, strategy_coverage
from trade.runner.identity import validate_strategy_ids


CURVES_REPORT_NAME = "strategy_curves.json"
LOGGER = logging.getLogger(__name__)


def strategy_live_points(db, strategy_id, baseline, settled_day):
    """Read the full strategy series independently of the currently connected account."""
    opening = baseline["initial_balance"]
    launch = datetime.fromisoformat(baseline["start_time"]).astimezone(timezone.utc).date()
    normalized = {}
    for day, raw in db.execute(
        "SELECT day,payload FROM utc_daily_equity WHERE strategy_id=? AND day<=? ORDER BY day",
        (strategy_id, str(settled_day)),
    ):
        snapshot = json.loads(raw)
        if "nav" in snapshot:
            normalized[date.fromisoformat(day)] = float(snapshot["nav"])
    first_fill = db.execute(
        "SELECT min(created_ms) FROM archive WHERE strategy_id=? AND stream='fills'",
        (strategy_id,),
    ).fetchone()[0]
    points = {
        date.fromisoformat(day): float(json.loads(payload)["equity"])
        for day, payload in db.execute(
            """SELECT day, payload FROM utc_daily_equity
               WHERE strategy_id=? AND day<=? ORDER BY day""",
            (strategy_id, str(settled_day)),
        )
    }
    if first_fill is not None:
        first_trade = datetime.fromtimestamp(first_fill / 1000, timezone.utc).date()
        launch = min(first_trade, min(points, default=first_trade))
        # Use settled bills before the first daily valuation. Never replace a
        # recorded equity observation with an account balance.
        stop = min(points, default=settled_day + timedelta(days=1)) - timedelta(days=1)
        if first_trade <= stop:
            try:
                coverage = strategy_coverage(
                    db, [strategy_id], "bills", left_ms=first_fill,
                    right_ms=day_stamp(stop + timedelta(days=1), timezone.utc),
                )
                first, last = complete_bill_dates(coverage, timezone.utc)
                start, end = max(first_trade, first), min(stop, last)
                if start <= end:
                    rows, metrics = report(db, [strategy_id], timezone.utc, start, end)
                    if metrics["opening_balance"] > 0:
                        opening = metrics["opening_balance"]
                        points.update((day, float(balance)) for day, balance, *_ in rows)
            except ValueError as exc:
                LOGGER.warning("Incomplete realized history for %s: %s", strategy_id, exc)
    if not opening or opening <= 0:
        raise ValueError("Strategy opening balance must be positive")
    return str(launch), [{"time": str(day), "value": normalized.get(day, points[day] / opening)} for day in sorted(points)]


def strategy_curve(record, root, db, strategy_id, baseline, settled_day):
    details = load_report_details(record, root)
    periods = [
        materialize_period_report(record.raw, period, details)
        for period in PERIODS if period in details.get("results", {})
    ]
    daily = combine_daily_account(*periods)
    backtest = {str(row["date"])[:10]: row["end_equity"] for row in daily if isfinite(row["end_equity"])}
    launch, live = strategy_live_points(db, strategy_id, baseline, settled_day)
    backtest_points = [
        {"time": day, "value": backtest[day]} for day in sorted(backtest)
        if launch is None or day < launch
    ]
    if not backtest_points or backtest_points[-1]["value"] <= 0:
        raise ValueError("Backtest has no positive ending equity before live trading")
    scale = backtest_points[-1]["value"]
    return {
        "strategy_hash": record.raw["params"]["hash"],
        "backtest": backtest_points,
        "live_start": launch,
        "live": [{"time": point["time"], "value": point["value"] * scale} for point in live],
    }


def publish_strategy_curves(directory, config_path, settled_day):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_strategy_ids(config["strategy"])
    baselines = json.loads((directory / "initial.json").read_text(encoding="utf-8"))
    by_report = defaultdict(list)
    for entry in config["strategy"]:
        if entry["strategy_id"] in baselines:
            path = (config_path.resolve().parent / entry["config_path"]).resolve()
            by_report[path].append((entry["strategy_id"], entry["hash"]))

    curves = {}
    with closing(connect(directory / "history.sqlite3")) as db:
        db.execute("BEGIN")
        for path, strategies in by_report.items():
            try:
                dataset = load_report_dataset(
                    [path.name], allowed_root=path.parent, deduplicate=False, allow_named_jsonl=True,
                )
            except (ValueError, OSError) as exc:
                LOGGER.warning("Cannot load backtest report %s: %s", path, exc)
                continue
            records = {}
            for record in dataset.records:
                records.setdefault(record.raw["params"].get("hash"), record)
            for strategy_id, strategy_hash in strategies:
                try:
                    curves[strategy_id] = strategy_curve(
                        records[strategy_hash], path.parent, db, strategy_id, baselines[strategy_id], settled_day,
                    )
                except (KeyError, ValueError, OSError) as exc:
                    LOGGER.warning("Cannot build equity curve for strategy %s: %s", strategy_hash, exc)

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(curves, handle, allow_nan=False)
            handle.close()
            temporary.replace(directory / CURVES_REPORT_NAME)
        finally:
            temporary.unlink(missing_ok=True)
